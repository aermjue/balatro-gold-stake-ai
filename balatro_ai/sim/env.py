"""High-fidelity Headless Balatro (Stake 1-8 / Gold Stake) Environment.

Matches the public interface of ``balatro_ai.client.BalatroClient`` and emits
``balatro_ai.engine.cards.GameState`` objects so all existing solvers run
unchanged on Linux/Colab/Windows at ~50-200x real-time speed.
"""
from __future__ import annotations

import copy
import hashlib
import math
import os
import random
import time
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

from balatro_ai.engine.cards import (
    HAND_ORDER,
    ID_TO_RANK,
    RANK_BASE_CHIPS,
    RANK_TO_ID,
    SUITS,
    BlindInfo,
    ConsumableCard,
    GameState,
    HandInfo,
    base_blind_amount,
    JokerCard,
    PlayingCard,
    ShopItem,
)
from balatro_ai.engine.joker_metadata import BLUEPRINT_INCOMPATIBLE_KEYS, ROLE_XMULT_KEYS
from balatro_ai.engine.poker import evaluate_poker_hand
from balatro_ai.engine.scorer import (
    ENHANCEMENT_BONUS_CHIPS,
    ENHANCEMENT_MULT,
    ENHANCEMENT_X_MULT,
    _ALL_SUITS,
    _HAND_XM_MAP,
    _PLANET_TO_HAND,
    _SUIT_JOKER_MAP,
    _resolve_blueprint_target,
    score_hand,
)
from balatro_ai.sim.catalog import (
    BASE_HANDS,
    BLINDS,
    BOOSTER_KEYS,
    BOOSTER_WEIGHTS,
    BOOSTERS,
    JOKERS,
    JOKERS_BY_RARITY,
    LEGENDARY_JOKERS,
    NORMAL_BOSSES,
    PLANET_KEYS,
    PLANETS,
    SHOP_EXCLUDED_JOKERS,
    SHOWDOWN_BOSSES,
    SPECTRAL_KEYS,
    SPECTRALS,
    TAGS,
    TAROT_KEYS,
    TAROTS,
    VOUCHER_KEYS,
    VOUCHERS,
)
from balatro_ai.solver.consumable_solver import (
    PLANET_HAND_MAP,
    decide_in_round_consumable,
    decide_shop_consumable,
    infer_primary_hand_and_suit,
    should_use_hex,
    solve_pack,
)
from balatro_ai.solver.hand_solver import solve_hand
import balatro_ai.solver.joker_order as joker_order_mod
from balatro_ai.solver.joker_order import (
    choose_acorn_slot_order,
    filter_acorn_assignments_after_play,
    init_acorn_assignments,
    optimize_play_and_joker_order,
    permute_acorn_assignments,
    update_acorn_assignments_after_discard,
    utility_joker_order,
)
from balatro_ai.solver.shop_solver import (
    _find_luchador_sell_index,
    _find_plant_pareidolia_sell_index,
    _weakest_sellable_joker,
    choose_ante8_boss_shop_override,
    choose_verdant_leaf_sell,
    estimate_build_power,
    estimate_build_power_for_jokers,
    solve_blind_select,
    solve_shop,
)


_PLANET_FOR_HAND: Dict[str, str] = {v: k for k, v in PLANET_HAND_MAP.items()}

_TAROT_HIGHLIGHT: Dict[str, Tuple[int, int]] = {
    "c_magician": (1, 2),
    "c_empress": (1, 2),
    "c_heirophant": (1, 2),
    "c_lovers": (1, 1),
    "c_chariot": (1, 1),
    "c_justice": (1, 1),
    "c_devil": (1, 1),
    "c_tower": (1, 1),
    "c_strength": (1, 2),
    "c_hanged_man": (1, 2),
    "c_death": (2, 2),
    "c_star": (1, 3),
    "c_moon": (1, 3),
    "c_sun": (1, 3),
    "c_world": (1, 3),
    "c_talisman": (1, 1),
    "c_aura": (1, 1),
    "c_deja_vu": (1, 1),
    "c_trance": (1, 1),
    "c_medium": (1, 1),
    "c_cryptid": (1, 1),
}

_HAND_LEVEL_UP: Dict[str, Tuple[int, int]] = {
    k: (int(v.get("l_chips", 15)), int(v.get("l_mult", 1)))
    for k, v in BASE_HANDS.items()
}

_PACK_TAG_TO_BOOSTER: Dict[str, str] = {
    "tag_buffoon": "p_buffoon_mega_1",
    "tag_charm": "p_arcana_mega_1",
    "tag_meteor": "p_celestial_mega_1",
    "tag_ethereal": "p_spectral_normal_1",
    "tag_standard": "p_standard_mega_1",
}

# Balatro 1.0.1o card.lua:1330-1336: Familiar / Grim / Incantation exclude m_stone
_SPECTRAL_CREATE_ENHANCEMENTS: Tuple[str, ...] = (
    "m_bonus",
    "m_mult",
    "m_wild",
    "m_glass",
    "m_steel",
    "m_gold",
    "m_lucky",
)


def _init_joker_ability(key: str) -> Dict[str, Any]:
    cdef = JOKERS.get(key, {})
    cfg = copy.deepcopy(cdef.get("config") or {})
    if not isinstance(cfg, dict):
        cfg = {}
    ab: Dict[str, Any] = dict(cfg)
    # Mirror Card:set_ability from card.lua so scorer.py & shop_solver.py always find normalized fields
    ab["name"] = cdef.get("name", key)
    ab["effect"] = cdef.get("effect", "")
    ab["set"] = "Joker"
    ab["mult"] = float(cfg.get("mult", 0) or 0)
    ab["t_mult"] = float(cfg.get("t_mult", 0) or 0)
    ab["t_chips"] = float(cfg.get("t_chips", 0) or 0)
    ab["x_mult"] = float(cfg.get("Xmult", 1.0) or 1.0)
    ab.pop("Xmult", None)
    ab["h_size"] = int(cfg.get("h_size", 0) or 0)
    ab["d_size"] = int(cfg.get("d_size", 0) or 0)
    ab["type"] = str(cfg.get("type", "") or "")
    if "extra" in cfg:
        ab["extra"] = copy.deepcopy(cfg["extra"])

    if key in ("j_green_joker", "j_ride_the_bus", "j_red_card", "j_flash", "j_spare_trousers", "j_ceremonial", "j_fortune_teller", "j_trousers", "j_supernova", "j_swashbuckler"):
        ab["mult"] = 0.0
    if key in ("j_square", "j_runner", "j_wee", "j_castle"):
        ex = ab.get("extra") if isinstance(ab.get("extra"), dict) else {}
        ex["chips"] = 0
        ab["extra"] = ex
    elif key == "j_hologram":
        ab["x_mult"] = 1.0
        ab["extra"] = float(ab.get("extra", 0.25) or 0.25)
    elif key == "j_constellation":
        ab["x_mult"] = 1.0
        ab["extra"] = float(ab.get("extra", 0.1) or 0.1)
    elif key in ("j_vampire", "j_lucky_cat", "j_madness", "j_glass", "j_obelisk", "j_campfire", "j_yorick", "j_hit_the_road"):
        ab["x_mult"] = 1.0
        if key == "j_yorick":
            ex = cfg.get("extra", {})
            ab["yorick_discards"] = int(ex.get("discards", 23) if isinstance(ex, dict) else 23)
    elif key == "j_caino":
        ab["caino_xmult"] = 1.0
        ab["extra"] = float(ab.get("extra", 1.0) or 1.0)
    elif key == "j_invisible":
        ab["invis_rounds"] = 0
        ab["extra"] = int(ab.get("extra", 2) or 2)
    elif key == "j_loyalty_card":
        ex = cfg.get("extra", {})
        ab["loyalty_remaining"] = int(ex.get("every", 5) if isinstance(ex, dict) else 5)
    elif key in ("j_selzer", "j_seltzer"):
        ab["extra"] = int(ab.get("extra", 10) or 10)
    elif key == "j_turtle_bean":
        ex = cfg.get("extra", {})
        hs_val = int(ex.get("h_size", 5) if isinstance(ex, dict) else 5)
        ab["h_size"] = hs_val
        ab["extra"] = {"h_size": hs_val, "h_mod": int(ex.get("h_mod", 1) if isinstance(ex, dict) else 1)}
    elif key == "j_ice_cream":
        ex = cfg.get("extra", {})
        ab["extra"] = {
            "chips": int(ex.get("chips", 100) if isinstance(ex, dict) else 100),
            "chip_mod": int(ex.get("chip_mod", 5) if isinstance(ex, dict) else 5),
        }
    elif key == "j_popcorn":
        ab["mult"] = float(cfg.get("mult", 20) or 20)
    elif key == "j_ramen":
        ab["x_mult"] = float(cfg.get("Xmult", 2.0) or 2.0)
    elif key == "j_egg":
        ab["extra"] = int(cfg.get("extra", 3) or 3)
    elif key == "j_rocket":
        ex = cfg.get("extra", {})
        ab["extra"] = {
            "dollars": int(ex.get("dollars", 1) if isinstance(ex, dict) else 1),
            "increase": int(ex.get("increase", 2) if isinstance(ex, dict) else 2),
        }
        ab.pop("dollars", None)
        ab.pop("increase", None)
    elif key == "j_stencil":
        ab.pop("x_mult", None)
    return ab


class _NoOpRngCtx:
    __slots__ = ()

    def __enter__(self) -> None:
        return None

    def __exit__(self, *args: Any) -> None:
        return None


_NOOP_RNG_CTX = _NoOpRngCtx()


class _SwapRngCtx:
    __slots__ = ("_client", "_key", "_prev")

    def __init__(self, client: "HeadlessBalatroClient", stream_key: str) -> None:
        self._client = client
        self._key = stream_key
        self._prev: Optional[random.Random] = None

    def __enter__(self) -> None:
        self._prev = self._client._rng
        self._client._rng = self._client._get_keyed_rng(self._key)

    def __exit__(self, *args: Any) -> None:
        if self._prev is not None:
            self._client._rng = self._prev


class HeadlessBalatroClient:
    """Pure-Python Balatro Gold Stake simulator mirroring BalatroClient's API."""

    def __init__(self, seed: Optional[str] = None, keyed_rng: bool = False) -> None:
        self._base_seed = seed
        self._keyed_rng = bool(keyed_rng)
        self._rng = random.Random(seed if seed is not None else None)
        self._keyed_seed_str: str = ""
        self._keyed_rngs: Dict[str, random.Random] = {}
        self._shop_reroll_seq: int = 0
        self._pack_open_seqs: Dict[Tuple[int, int, str], int] = {}
        if self._keyed_rng:
            self._keyed_seed_str = str(seed) if seed is not None else str(self._rng.getrandbits(64))
        self._sort_counter = 100
        self._state_name = "MENU"
        self._won = False
        self._game_over = False
        self._deck = "b_yellow"
        self._stake = 8
        self._ante = 1
        self._blind_ante = 1
        self._round = 0
        self._money = 4
        self._bankrupt_at = 0
        self._interest_cap = 25
        self._interest_amount = 1
        self._skips = 0
        self._tarots_used = 0
        self._planets_used: set[str] = set()
        self._starting_deck_size = 52
        self._chips = 0.0
        self._round_eval_dollars = 0
        self._base_hands = 4
        self._base_discards = 3
        self._hands_left = 4
        self._discards_left = 3
        self._hands_played = 0
        self._discards_used = 0
        self._unused_discards = 0
        self._total_hands_played = 0
        self._jokers_purchased = 0
        self._hand_size = 8
        self._temp_hand_size_bonus = 0
        self._joker_slots = 5
        self._consumable_slots = 2
        self._blind_on_deck = "Small"
        self._boss_rerolled = False
        self._last_tarot_planet: Optional[str] = None
        self._ectoplasm_uses = 0
        self._gros_michel_extinct = False
        self._first_shop_buffoon = False

        self._full_deck: List[PlayingCard] = []
        self._draw_pile: List[PlayingCard] = []
        self._hand: List[PlayingCard] = []
        self._played_this_ante_ids: set[int] = set()
        self._jokers: List[JokerCard] = []
        self._consumables: List[ConsumableCard] = []
        self._hands: Dict[str, HandInfo] = {}
        self._hands_played_this_round: List[str] = []
        self._vouchers: List[str] = []
        self._tags: List[str] = []
        self._targets: Dict[str, Any] = {}
        self._blind_choices: Dict[str, Dict[str, Any]] = {}
        self._blind = BlindInfo()

        self._shop_jokers: List[ShopItem] = []
        self._shop_vouchers: List[ShopItem] = []
        self._shop_boosters: List[ShopItem] = []
        self._current_ante_voucher: Optional[str] = None
        self._reroll_cost = 5
        self._base_reroll_cost = 5
        self._free_rerolls = 0
        self._coupon_free = False
        self._coupon_sort_ids: set[int] = set()
        self._discount_percent = 0

        self._pack_cards: List[Dict[str, Any]] = []
        self._pack_choices_left = 0
        self._pack_type = ""
        self._return_state_after_pack = "SHOP"
        self._used_bosses: set[str] = set()
        self._card_played_flag: Dict[int, bool] = {}
        self._crimson_heart_prepped: bool = False
        self._cons_extra_value: Dict[int, int] = {}

    def _get_keyed_rng(self, stream_key: str) -> random.Random:
        rng = self._keyed_rngs.get(stream_key)
        if rng is None:
            digest = hashlib.blake2b(
                f"{self._keyed_seed_str}|{stream_key}".encode("utf-8"),
                digest_size=8,
            ).digest()
            rng = random.Random(int.from_bytes(digest, "little"))
            self._keyed_rngs[stream_key] = rng
        return rng

    def _use_rng(self, stream_key: str) -> Any:
        if not self._keyed_rng:
            return _NOOP_RNG_CTX
        return _SwapRngCtx(self, stream_key)

    def _next_id(self) -> int:
        self._sort_counter += 1
        return self._sort_counter

    def __enter__(self) -> "HeadlessBalatroClient":
        return self

    def __exit__(self, *args: Any) -> None:
        return None

    def set_speed(self, mode: str = "turbo") -> None:
        return None

    def switch_profile(self, profile: int = 3, name: str = "AI_BOT", unlock_all: bool = True) -> None:
        return None

    def wait_ready(
        self,
        timeout: float = 20.0,
        poll_interval: float = 0.004,
        require_states: Optional[set[str]] = None,
        ignore_terminal: bool = False,
    ) -> GameState:
        return self.get_state()

    def dismiss_win(self) -> None:
        self._state_name = "MENU"

    def _make_card(
        self,
        rank_id: int,
        suit: str,
        enhancement: str = "none",
        edition: Optional[str] = None,
        seal: Optional[str] = None,
    ) -> PlayingCard:
        return PlayingCard(
            index=0,
            sort_id=self._next_id(),
            rank=ID_TO_RANK[rank_id],
            rank_id=rank_id,
            suit=suit,
            base_chips=RANK_BASE_CHIPS[rank_id],
            enhancement=enhancement,
            edition=edition,
            seal=seal,
        )

    def _build_starting_deck(self, deck: str) -> List[PlayingCard]:
        cards: List[PlayingCard] = []
        if deck == "b_checkered":
            suits = ("Spades", "Spades", "Hearts", "Hearts")
            for s in suits:
                for rid in range(2, 15):
                    cards.append(self._make_card(rid, s))
        elif deck == "b_abandoned":
            for s in SUITS:
                for rid in (2, 3, 4, 5, 6, 7, 8, 9, 10, 14):
                    cards.append(self._make_card(rid, s))
        elif deck == "b_erratic":
            with self._use_rng("init:deck"):
                for _ in range(52):
                    cards.append(self._make_card(self._rng.randint(2, 14), self._rng.choice(SUITS)))
        else:
            for s in SUITS:
                for rid in range(2, 15):
                    cards.append(self._make_card(rid, s))
        return cards

    def _blind_amount(self, ante: int) -> int:
        base = base_blind_amount(ante, self._stake)
        if self._deck == "b_plasma":
            base *= 2
        return int(base)

    def _pick_tag(self, ante: int) -> str:
        cands = [
            k for k, v in TAGS.items()
            if (v.get("min_ante") is None or int(v["min_ante"]) <= ante)
        ]
        return self._rng.choice(cands or ["tag_investment"])

    def _pick_boss(self, ante: int) -> str:
        if ante >= 8 and ante % 8 == 0:
            pool = [b for b in SHOWDOWN_BOSSES if b not in self._used_bosses] or list(SHOWDOWN_BOSSES)
        else:
            pool = []
            for b in NORMAL_BOSSES:
                if b in self._used_bosses:
                    continue
                bdef = BLINDS.get(b, {})
                boss_meta = bdef.get("boss") or {}
                bmin = int(boss_meta.get("min", 1) or 1)
                bmax = int(boss_meta.get("max", 10) or 10)
                if bmin <= ante <= bmax:
                    pool.append(b)
            if not pool:
                pool = list(NORMAL_BOSSES)
        with self._use_rng(f"ante:{ante}:boss"):
            choice = self._rng.choice(pool)
        self._used_bosses.add(choice)
        return choice

    def _roll_ante_blinds(self, ante: int) -> None:
        base = self._blind_amount(ante)
        boss_key = self._pick_boss(ante)
        bdef = BLINDS.get(boss_key, {})
        vis_hands = [h for h, info in self._hands.items() if info.visible] or ["Pair"]
        with self._use_rng(f"ante:{ante}:tags"):
            small_tag = self._pick_tag(ante)
            small_entry: Dict[str, Any] = {
                "key": "bl_small",
                "name": "Small Blind",
                "state": "Select",
                "tag_key": small_tag,
                "chips_needed": base,
            }
            if small_tag == "tag_orbital":
                small_entry["orbital_hand"] = self._rng.choice(vis_hands)
            big_tag = self._pick_tag(ante)
            big_entry: Dict[str, Any] = {
                "key": "bl_big",
                "name": "Big Blind",
                "state": "Upcoming",
                "tag_key": big_tag,
                "chips_needed": int(base * 1.5),
            }
            if big_tag == "tag_orbital":
                big_entry["orbital_hand"] = self._rng.choice(vis_hands)
        self._blind_choices = {
            "Small": small_entry,
            "Big": big_entry,
            "Boss": {
                "key": boss_key,
                "name": bdef.get("name", boss_key),
                "state": "Upcoming",
                "tag_key": None,
                "chips_needed": int(base * float(bdef.get("mult", 2.0) or 2.0)),
            },
        }
        self._blind_on_deck = "Small"
        self._boss_rerolled = False
        self._played_this_ante_ids.clear()
        for c in self._full_deck:
            c.played_this_ante = False
        with self._use_rng(f"ante:{ante}:voucher"):
            self._current_ante_voucher = self._roll_voucher_key()

    def _most_played_hand(self, visible_only: bool = False) -> Optional[str]:
        best_hand: Optional[str] = None
        best_p = 0
        for hname in HAND_ORDER:
            info = self._hands.get(hname)
            if info is None:
                continue
            if visible_only and not info.visible:
                continue
            if info.played > best_p:
                best_p = info.played
                best_hand = hname
        return best_hand

    def _roll_round_targets(self) -> None:
        with self._use_rng(f"combat:{self._ante}:{self._round}:targets"):
            self._roll_round_targets_impl()

    def _roll_round_targets_impl(self) -> None:
        live_cards = self._full_deck or self._build_starting_deck(self._deck)
        non_stone = [c for c in live_cards if not c.is_stone]
        if non_stone:
            mail_c = self._rng.choice(non_stone)
            idol_c = self._rng.choice(non_stone)
            castle_c = self._rng.choice(non_stone)
            mail_rank, mail_rank_id = mail_c.rank, mail_c.rank_id
            idol_rank, idol_suit = idol_c.rank, idol_c.suit
            castle_suit = castle_c.suit
        else:
            mail_rank, mail_rank_id = "Ace", 14
            idol_rank, idol_suit = "Ace", "Spades"
            castle_suit = "Spades"
        prev_ancient = self._targets.get("ancient_suit")
        suit_pool = [s for s in SUITS if s != prev_ancient] or list(SUITS)
        vis_hands = [h for h, info in self._hands.items() if info.visible]
        prev_todo = self._targets.get("to_do_hand")
        todo_pool = [h for h in vis_hands if h != prev_todo] or vis_hands or ["Pair"]
        new_todo = self._rng.choice(todo_pool)
        most_hand = self._most_played_hand() or "High Card"
        self._targets = {
            "mail_rank": mail_rank,
            "mail_rank_id": mail_rank_id,
            "idol_rank": idol_rank,
            "idol_suit": idol_suit,
            "ancient_suit": self._rng.choice(suit_pool),
            "castle_suit": castle_suit,
            "to_do_hand": new_todo,
            "most_played_poker_hand": most_hand,
            "current_hand_name": "",
            "discount_percent": self._discount_percent,
        }
        for j in self._jokers:
            if j.key == "j_todo_list":
                j.ability["to_do_poker_hand"] = new_todo

    def start_run(self, deck: str = "b_yellow", stake: int = 8, seed: Optional[str] = None) -> GameState:
        use_seed = seed if seed is not None else self._base_seed
        self._rng = random.Random(use_seed if use_seed is not None else None)
        if self._keyed_rng:
            self._keyed_seed_str = str(use_seed) if use_seed is not None else str(self._rng.getrandbits(64))
            self._keyed_rngs.clear()
        self._shop_reroll_seq = 0
        self._pack_open_seqs.clear()
        self._sort_counter = 100
        self._won = False
        self._game_over = False
        self._deck = deck
        self._stake = stake
        self._ante = 1
        self._blind_ante = 1
        self._round = 0
        self._money = 4
        self._bankrupt_at = 0
        self._interest_cap = 25
        self._interest_amount = 1
        self._skips = 0
        self._tarots_used = 0
        self._planets_used.clear()
        self._chips = 0.0
        self._round_eval_dollars = 0
        self._base_hands = 4
        self._base_discards = 2 if stake >= 5 else 3
        self._hand_size = 8
        self._temp_hand_size_bonus = 0
        self._joker_slots = 5
        self._consumable_slots = 2
        self._unused_discards = 0
        self._total_hands_played = 0
        self._jokers_purchased = 0
        self._last_tarot_planet = None
        self._ectoplasm_uses = 0
        self._gros_michel_extinct = False
        self._first_shop_buffoon = False
        self._discount_percent = 0
        self._base_reroll_cost = 5
        self._reroll_cost = 5
        self._free_rerolls = 0
        self._coupon_free = False
        self._coupon_sort_ids.clear()
        self._used_bosses.clear()
        self._jokers = []
        self._consumables = []
        self._vouchers = []
        self._tags = []
        self._shop_jokers = []
        self._shop_vouchers = []
        self._shop_boosters = []
        self._pack_cards = []
        self._pack_choices_left = 0
        self._crimson_heart_prepped = False
        self._cons_extra_value.clear()

        # Apply deck starting modifiers
        if deck == "b_yellow":
            self._money += 10
        elif deck == "b_blue":
            self._base_hands += 1
        elif deck == "b_red":
            self._base_discards += 1
        elif deck == "b_black":
            self._joker_slots += 1
            self._base_hands = max(1, self._base_hands - 1)
        elif deck == "b_magic":
            self._vouchers.append("v_crystal_ball")
            self._consumable_slots += 1
            self._add_consumable("c_fool")
            self._add_consumable("c_fool")
        elif deck == "b_nebula":
            self._vouchers.append("v_telescope")
            self._consumable_slots = max(1, self._consumable_slots - 1)
        elif deck == "b_ghost":
            self._add_consumable("c_hex")
        elif deck == "b_painted":
            self._hand_size += 2
            self._joker_slots = max(1, self._joker_slots - 1)

        self._full_deck = self._build_starting_deck(deck)
        self._starting_deck_size = len(self._full_deck)
        self._draw_pile = list(self._full_deck)
        self._hand = []
        self._hands_left, self._discards_left = self._effective_hands_discards()
        self._jokers_purchased = 0

        self._hands = {
            hname: HandInfo(
                name=hname,
                visible=bool(hdef.get("visible", True)),
                level=1,
                chips=int(hdef.get("chips", 10)),
                mult=int(hdef.get("mult", 1)),
                l_chips=int(hdef.get("l_chips", 15)),
                l_mult=int(hdef.get("l_mult", 1)),
                played=0,
                played_this_round=0,
            )
            for hname, hdef in BASE_HANDS.items()
        }

        self._roll_ante_blinds(1)
        self._roll_round_targets()
        self._state_name = "BLIND_SELECT"
        return self.get_state()

    def _prob_mult(self) -> float:
        oops = sum(1 for j in self._jokers if not j.debuff and j.key == "j_oops")
        return float(2 ** oops)

    def _discounted_cost(self, base_cost: int, ignore_coupon: bool = False) -> int:
        if self._coupon_free and not ignore_coupon:
            return 0
        c = int(math.floor((base_cost + 0.5) * (100 - self._discount_percent) / 100.0))
        return max(1, c) if base_cost > 0 else 0

    def _owned_joker_keys(self) -> set[str]:
        used = {j.key for j in self._jokers}
        used.update(it.key for it in self._shop_jokers if it.key)
        used.update(str(pc.get("key") or "") for pc in self._pack_cards if pc.get("key"))
        return used

    def _has_showman(self) -> bool:
        return any(not j.debuff and j.key in ("j_ring_master", "j_showman") for j in self._jokers)

    def _used_consumable_keys(self) -> set[str]:
        if self._has_showman():
            return set()
        used = {c.key for c in self._consumables}
        used.update(it.key for it in self._shop_jokers if it.key)
        used.update(str(pc.get("key") or "") for pc in self._pack_cards if pc.get("key"))
        return used

    def _visible_planet_keys(self) -> List[str]:
        vis = [
            pk for pk in PLANET_KEYS
            if self._hands.get(PLANET_HAND_MAP.get(pk, ""), HandInfo("")).visible
        ]
        return vis or PLANET_KEYS

    def _joker_gate_ok(self, key: str) -> bool:
        gate_map = {
            "j_stone": "m_stone",
            "j_steel_joker": "m_steel",
            "j_glass": "m_glass",
            "j_ticket": "m_gold",
            "j_lucky_cat": "m_lucky",
        }
        req = gate_map.get(key)
        if req is None:
            return True
        return any(c.enhancement == req for c in self._full_deck)

    def _resolve_sim_blueprint_target(self, idx: int) -> Optional[JokerCard]:
        visited: set[int] = set()
        cur_idx = idx
        while True:
            if cur_idx in visited or cur_idx < 0 or cur_idx >= len(self._jokers):
                return None
            visited.add(cur_idx)
            j = self._jokers[cur_idx]
            if j.debuff:
                return None
            if j.key == "j_blueprint":
                cur_idx = cur_idx + 1
            elif j.key == "j_brainstorm":
                cur_idx = 0
            else:
                if j.key in BLUEPRINT_INCOMPATIBLE_KEYS:
                    return None
                return j

    def _count_joker_copies(self, target_key: str) -> int:
        cnt = 0
        for idx, j in enumerate(self._jokers):
            if j.debuff:
                continue
            if j.key == target_key:
                cnt += 1
            elif j.key in ("j_blueprint", "j_brainstorm"):
                tgt = self._resolve_sim_blueprint_target(idx)
                if tgt is not None and not tgt.debuff and tgt.key == target_key:
                    cnt += 1
        return cnt

    def _apply_joker_stickers(self, j: JokerCard) -> None:
        if self._stake < 4:
            return
        cdef = JOKERS.get(j.key, {})
        poll = self._rng.random()
        if poll > 0.70 and cdef.get("eternal_compat", True):
            j.eternal = True
            j.can_sell = False
        elif self._stake >= 7 and 0.40 < poll <= 0.70 and cdef.get("perishable_compat", True):
            j.perishable = True
            j.perish_tally = 5
        if self._stake >= 8 and self._rng.random() > 0.70:
            j.rental = True
            j.cost = 1
            j.sell_cost = 1

    def _roll_edition(self, is_joker: bool = True, rate_mult: float = 1.0) -> Optional[str]:
        mult = rate_mult
        if "v_glow_up" in self._vouchers:
            mult *= 4.0
        elif "v_hone" in self._vouchers:
            mult *= 2.0
        r = self._rng.random()
        if is_joker and r < 0.003 * rate_mult:
            return "negative"
        if r < 0.006 * mult:
            return "polychrome"
        if r < 0.020 * mult:
            return "holo"
        if r < 0.040 * mult:
            return "foil"
        return None

    def _create_random_joker(self, rarity: Optional[int] = None, legendary: bool = False) -> Optional[JokerCard]:
        if len(self._jokers) >= self._effective_joker_slots():
            return None
        owned = set() if self._has_showman() else self._owned_joker_keys()
        if legendary:
            pool = [k for k in LEGENDARY_JOKERS if k not in owned] or ["j_joker"]
        else:
            if rarity is None:
                rr = self._rng.random()
                rarity = 1 if rr < 0.70 else (2 if rr < 0.95 else 3)
            pool = [
                k for k in JOKERS_BY_RARITY.get(rarity, [])
                if k not in owned
                and self._joker_gate_ok(k)
                and not (k == "j_gros_michel" and self._gros_michel_extinct)
                and (k not in SHOP_EXCLUDED_JOKERS or (k == "j_cavendish" and self._gros_michel_extinct))
            ] or ["j_joker"]
        key = self._rng.choice(pool)
        ed = self._roll_edition(is_joker=True)
        return self._add_joker(key, edition=ed)

    def _add_random_tarot(self) -> Optional[ConsumableCard]:
        if len(self._consumables) >= self._effective_consumable_slots():
            return None
        used_c = self._used_consumable_keys()
        pool_t = [k for k in TAROT_KEYS if k not in used_c] or TAROT_KEYS
        return self._add_consumable(self._rng.choice(pool_t))

    def _make_shop_joker(
        self,
        index: int,
        forced_key: Optional[str] = None,
        forced_rarity: Optional[int] = None,
        forced_edition: Optional[str] = None,
        apply_stickers: bool = True,
    ) -> ShopItem:
        owned = set() if self._has_showman() else self._owned_joker_keys()
        if forced_key:
            key = forced_key
        else:
            if forced_rarity is not None:
                rarity = forced_rarity
            else:
                rr = self._rng.random()
                rarity = 1 if rr < 0.70 else (2 if rr < 0.95 else 3)
            pool = [
                k for k in JOKERS_BY_RARITY.get(rarity, [])
                if k not in owned
                and self._joker_gate_ok(k)
                and not (k == "j_gros_michel" and self._gros_michel_extinct)
                and (k not in SHOP_EXCLUDED_JOKERS or (k == "j_cavendish" and self._gros_michel_extinct))
            ]
            if not pool:
                pool = [
                    k for k in JOKERS_BY_RARITY[1]
                    if k not in owned
                    and self._joker_gate_ok(k)
                    and not (k == "j_gros_michel" and self._gros_michel_extinct)
                    and (k not in SHOP_EXCLUDED_JOKERS or (k == "j_cavendish" and self._gros_michel_extinct))
                ] or ["j_joker"]
            key = self._rng.choice(pool)
        jdef = JOKERS[key]
        ed = forced_edition if forced_edition is not None else self._roll_edition(is_joker=True)
        base_cost = int(jdef.get("cost", 4) or 4)
        if ed == "foil":
            base_cost += 2
        elif ed == "holo":
            base_cost += 3
        elif ed in ("polychrome", "negative"):
            base_cost += 5
        cost = self._discounted_cost(base_cost)
        tmp_j = JokerCard(
            index=index,
            sort_id=self._next_id(),
            key=key,
            name=jdef["name"],
            rarity=int(jdef["rarity"]),
            cost=cost,
            sell_cost=max(1, cost // 2),
            edition=ed,
            ability=_init_joker_ability(key),
        )
        if apply_stickers:
            self._apply_joker_stickers(tmp_j)
        if self._coupon_free:
            tmp_j.cost = 0
            self._coupon_sort_ids.add(tmp_j.sort_id)
        return ShopItem(
            index=index,
            sort_id=tmp_j.sort_id,
            key=key,
            set="Joker",
            name=jdef["name"],
            cost=tmp_j.cost,
            edition=tmp_j.edition,
            rarity=tmp_j.rarity,
            eternal=tmp_j.eternal,
            perishable=tmp_j.perishable,
            perish_tally=tmp_j.perish_tally,
            rental=tmp_j.rental,
            ability=tmp_j.ability,
        )

    def _make_shop_consumable(self, index: int, cset: Optional[str] = None, forced_key: Optional[str] = None) -> ShopItem:
        if forced_key:
            key = forced_key
            if key in PLANETS:
                cset = "Planet"
                cdef = PLANETS[key]
            elif key in SPECTRALS:
                cset = "Spectral"
                cdef = SPECTRALS[key]
            else:
                cset = "Tarot"
                cdef = TAROTS[key]
        else:
            used_c = self._used_consumable_keys()
            if cset is None:
                cset = "Tarot" if self._rng.random() < 0.50 else "Planet"
            if cset == "Planet":
                v_planets = self._visible_planet_keys()
                pool_p = [k for k in v_planets if k not in used_c] or v_planets
                key = self._rng.choice(pool_p)
                cdef = PLANETS[key]
            elif cset == "Spectral":
                pool_s = [k for k in SPECTRAL_KEYS if k not in used_c and k not in ("c_soul", "c_black_hole")] or SPECTRAL_KEYS
                key = self._rng.choice(pool_s)
                cdef = SPECTRALS[key]
            else:
                pool_t = [k for k in TAROT_KEYS if k not in used_c] or TAROT_KEYS
                key = self._rng.choice(pool_t)
                cdef = TAROTS[key]
        cost = (
            0
            if (cset == "Planet" and self._has_joker("j_astronomer"))
            else self._discounted_cost(int(cdef.get("cost", 3) or 3))
        )
        sid = self._next_id()
        if self._coupon_free:
            self._coupon_sort_ids.add(sid)
        return ShopItem(
            index=index,
            sort_id=sid,
            key=key,
            set=cset,
            name=cdef["name"],
            cost=cost,
            can_buy_and_use=self._can_use_consumable_key(key, cset, from_shop=True),
        )

    def _roll_voucher_key(self) -> Optional[str]:
        avail = []
        for k in VOUCHER_KEYS:
            if k in self._vouchers:
                continue
            reqs = VOUCHERS[k].get("requires") or []
            if all(r in self._vouchers for r in reqs):
                avail.append(k)
        return self._rng.choice(avail) if avail else None

    def _shop_category_weights(self) -> Tuple[float, float, float, float, float]:
        joker_w = 20.0
        tarot_w = 4.0 * (8.0 if "v_tarot_tycoon" in self._vouchers else (2.4 if "v_tarot_merchant" in self._vouchers else 1.0))
        planet_w = 4.0 * (8.0 if "v_planet_tycoon" in self._vouchers else (2.4 if "v_planet_merchant" in self._vouchers else 1.0))
        playing_w = 4.0 if "v_magic_trick" in self._vouchers else 0.0
        spectral_w = 2.0 if self._deck == "b_ghost" else 0.0
        return (joker_w, tarot_w, planet_w, playing_w, spectral_w)

    def _apply_store_joker_modify(self, item: ShopItem) -> None:
        if item.set != "Joker" or item.edition is not None:
            return
        ed_map = {
            "tag_foil": "foil",
            "tag_holo": "holo",
            "tag_polychrome": "polychrome",
            "tag_negative": "negative",
        }
        for i, tag in enumerate(self._tags):
            ed_name = ed_map.get(tag)
            if ed_name is not None:
                self._tags.pop(i)
                item.edition = ed_name
                item.cost = 0
                self._coupon_sort_ids.add(item.sort_id)
                return

    def _roll_shop_slot(self, idx: int) -> ShopItem:
        i = 0
        while i < len(self._tags):
            tag = self._tags[i]
            if tag == "tag_rare":
                self._tags.pop(i)
                owned_rares = {j.key for j in self._jokers if j.rarity == 3}
                if len(owned_rares) < len(JOKERS_BY_RARITY[3]):
                    sj = self._make_shop_joker(idx, forced_rarity=3)
                    sj.cost = 0
                    self._coupon_sort_ids.add(sj.sort_id)
                    self._apply_store_joker_modify(sj)
                    return sj
                continue
            if tag == "tag_uncommon":
                self._tags.pop(i)
                sj = self._make_shop_joker(idx, forced_rarity=2)
                sj.cost = 0
                self._coupon_sort_ids.add(sj.sort_id)
                self._apply_store_joker_modify(sj)
                return sj
            i += 1
        joker_w, tarot_w, planet_w, playing_w, spectral_w = self._shop_category_weights()
        kind = self._rng.choices(
            ["Joker", "Tarot", "Planet", "Playing", "Spectral"],
            weights=[joker_w, tarot_w, planet_w, playing_w, spectral_w],
            k=1,
        )[0]
        if kind == "Joker":
            sj = self._make_shop_joker(idx)
            self._apply_store_joker_modify(sj)
            return sj
        if kind in ("Tarot", "Planet", "Spectral"):
            return self._make_shop_consumable(idx, cset=kind)
        card = self._roll_standard_playing_card(force_magic_trick=True)
        cset_card = "Enhanced" if card.enhancement != "none" else "Default"
        ckey_card = card.enhancement if card.enhancement != "none" else "c_base"
        ed_extra = (
            2 if card.edition == "foil"
            else 3 if card.edition == "holo"
            else 5 if card.edition == "polychrome"
            else 0
        )
        sid = self._next_id()
        if self._coupon_free:
            self._coupon_sort_ids.add(sid)
        return ShopItem(
            index=idx,
            sort_id=sid,
            key=ckey_card,
            set=cset_card,
            name=f"{card.rank} of {card.suit}",
            cost=self._discounted_cost(1 + ed_extra),
            edition=card.edition,
            card=card,
        )

    def _populate_shop(self, is_reroll: bool = False) -> None:
        if is_reroll:
            rr_k = self._shop_reroll_seq
            self._shop_reroll_seq += 1
            skey = f"shop:{self._ante}:{self._round}:rr:{rr_k}"
        else:
            self._shop_reroll_seq = 0
            skey = f"shop:{self._ante}:{self._round}:init"
        with self._use_rng(skey):
            self._populate_shop_impl(is_reroll=is_reroll)

    def _populate_shop_impl(self, is_reroll: bool = False) -> None:
        if not is_reroll:
            self._coupon_sort_ids.clear()
            if not self._coupon_free and "tag_coupon" in self._tags:
                self._tags.remove("tag_coupon")
                self._coupon_free = True
        slots = 2 + (1 if "v_overstock_norm" in self._vouchers else 0) + (1 if "v_overstock_plus" in self._vouchers else 0)
        self._shop_jokers = []
        for idx in range(1, slots + 1):
            self._shop_jokers.append(self._roll_shop_slot(idx))

        if not is_reroll:
            self._shop_vouchers = []
            if self._current_ante_voucher and self._current_ante_voucher not in self._vouchers:
                vdef = VOUCHERS[self._current_ante_voucher]
                self._shop_vouchers.append(
                    ShopItem(
                        index=1,
                        sort_id=self._next_id(),
                        key=self._current_ante_voucher,
                        set="Voucher",
                        name=vdef["name"],
                        cost=self._discounted_cost(int(vdef.get("cost", 10) or 10), ignore_coupon=True),
                    )
                )
            while "tag_voucher" in self._tags:
                self._tags.remove("tag_voucher")
                shown_v = {v.key for v in self._shop_vouchers}
                avail_extra_v = [
                    k for k in VOUCHER_KEYS
                    if k not in self._vouchers
                    and k != self._current_ante_voucher
                    and k not in shown_v
                    and all(r in self._vouchers for r in (VOUCHERS[k].get("requires") or []))
                ]
                if avail_extra_v:
                    with self._use_rng(f"shop:{self._ante}:{self._round}:tag_voucher"):
                        evk = self._rng.choice(avail_extra_v)
                    evdef = VOUCHERS[evk]
                    self._shop_vouchers.append(
                        ShopItem(
                            index=len(self._shop_vouchers) + 1,
                            sort_id=self._next_id(),
                            key=evk,
                            set="Voucher",
                            name=evdef["name"],
                            cost=self._discounted_cost(int(evdef.get("cost", 10) or 10), ignore_coupon=True),
                        )
                    )
            self._shop_boosters = []
            astro = self._has_joker("j_astronomer")
            for idx in (1, 2):
                if idx == 1 and not self._first_shop_buffoon:
                    self._first_shop_buffoon = True
                    bkey = self._rng.choice(["p_buffoon_normal_1", "p_buffoon_normal_2"])
                else:
                    bkey = self._rng.choices(BOOSTER_KEYS, weights=BOOSTER_WEIGHTS, k=1)[0]
                bdef = BOOSTERS[bkey]
                bname = str(bdef["name"])
                bsid = self._next_id()
                if self._coupon_free:
                    self._coupon_sort_ids.add(bsid)
                bcost = 0 if (astro and "Celestial" in bname) else self._discounted_cost(int(bdef.get("cost", 4) or 4))
                self._shop_boosters.append(
                    ShopItem(
                        index=idx,
                        sort_id=bsid,
                        key=bkey,
                        set="Booster",
                        name=bname,
                        cost=bcost,
                        choose=int(bdef.get("choose", 1) or 1),
                        extra=int(bdef.get("extra", 3) or 3),
                    )
                )
            self._coupon_free = False

    def _roll_standard_playing_card(self, force_magic_trick: bool = False, in_pack: bool = False) -> PlayingCard:
        c = self._make_card(self._rng.randint(2, 14), self._rng.choice(SUITS))
        if in_pack or "v_illusion" in self._vouchers:
            if self._rng.random() < 0.40:
                c.enhancement = self._rng.choice(["m_bonus", "m_mult", "m_wild", "m_glass", "m_steel", "m_stone", "m_gold", "m_lucky"])
        if in_pack:
            ed = self._roll_edition(is_joker=False, rate_mult=2.0)
            if ed in ("foil", "holo", "polychrome"):
                c.edition = ed
        elif "v_illusion" in self._vouchers:
            if self._rng.random() < 0.20:
                c.edition = self._rng.choices(["foil", "holo", "polychrome"], weights=[50, 35, 15], k=1)[0]
        if in_pack and self._rng.random() < 0.20:
            c.seal = self._rng.choice(["Gold", "Red", "Blue", "Purple"])
        return c

    def _effective_hand_size(self) -> int:
        hs = self._hand_size + self._temp_hand_size_bonus
        for j in self._jokers:
            if j.debuff:
                continue
            if j.key == "j_juggler":
                hs += 1
            elif j.key == "j_troubadour":
                hs += 2
            elif j.key == "j_turtle_bean":
                ex_tb = j.ability.get("extra") if isinstance(j.ability.get("extra"), dict) else {}
                hs += int(j.ability.get("h_size", ex_tb.get("h_size", 5)) or 0)
            elif j.key == "j_stuntman":
                hs -= 2
            elif j.key == "j_merry_andy":
                hs -= 1
        if self._blind.key == "bl_manacle" and not self._blind.disabled:
            hs -= 1
        return max(1, hs)

    def _effective_hands_discards(self) -> Tuple[int, int]:
        h = self._base_hands
        d = self._base_discards
        if "v_grabber" in self._vouchers:
            h += 1
        if "v_nacho_tong" in self._vouchers:
            h += 1
        if "v_wasteful" in self._vouchers:
            d += 1
        if "v_recyclomancy" in self._vouchers:
            d += 1
        for j in self._jokers:
            if j.debuff:
                continue
            if j.key == "j_troubadour":
                h = max(1, h - 1)
            elif j.key == "j_merry_andy":
                d += 3
            elif j.key == "j_drunkard":
                d += 1
        # Burglar + Blueprint/Brainstorm handled at blind select start
        return max(1, h), max(0, d)

    def _refresh_card_debuffs(self) -> None:
        all_cards = list({id(c): c for c in (*self._full_deck, *self._hand)}.values())
        if self._blind.disabled:
            for c in all_cards:
                c.debuff = False
            return

        bkey = self._blind.key
        smeared_on = self._has_joker("j_smeared")
        parei_on = self._has_joker("j_pareidolia")
        for c in all_cards:
            deb = False
            if bkey == "bl_head" and c.is_suit("Hearts", smeared=smeared_on, ignore_debuff=True, flush_calc=False):
                deb = True
            elif bkey == "bl_goad" and c.is_suit("Spades", smeared=smeared_on, ignore_debuff=True, flush_calc=False):
                deb = True
            elif bkey == "bl_window" and c.is_suit("Diamonds", smeared=smeared_on, ignore_debuff=True, flush_calc=False):
                deb = True
            elif bkey == "bl_club" and c.is_suit("Clubs", smeared=smeared_on, ignore_debuff=True, flush_calc=False):
                deb = True
            elif bkey == "bl_plant" and c.is_face(pareidolia=parei_on, ignore_debuff=True):
                deb = True
            elif bkey == "bl_pillar" and c.sort_id in self._played_this_ante_ids:
                deb = True
            elif bkey == "bl_final_leaf":
                deb = True
            c.debuff = deb

    def _apply_blind_debuffs(self, crimson_heart_trigger: bool = False) -> None:
        self._refresh_card_debuffs()
        if self._blind.disabled:
            for j in self._jokers:
                j.debuff = (j.perishable and j.perish_tally == 0)
            return

        bkey = self._blind.key
        if bkey == "bl_final_heart" and self._jokers:
            if not crimson_heart_trigger:
                return
            prev_heart = {id(j) for j in self._jokers if j.debuff and not (j.perishable and j.perish_tally == 0)}
            for j in self._jokers:
                j.debuff = (j.perishable and j.perish_tally == 0)
            live = [j for j in self._jokers if not j.debuff]
            if live:
                pool = [j for j in live if id(j) not in prev_heart] or live
                self._rng.choice(pool).debuff = True

    def _disable_active_blind(self) -> None:
        """Disable the active Boss Blind matching Blind:disable() in blind.lua:356-415."""
        if not self._blind.boss or self._blind.disabled:
            return
        bkey = self._blind.key
        self._blind.disabled = True
        self._crimson_heart_prepped = False
        if bkey in ("bl_wall", "bl_final_vessel"):
            self._blind.chips_needed = int(self._blind_amount(self._ante) * 2)
        elif bkey == "bl_needle":
            h_eff, _ = self._effective_hands_discards()
            h_eff += 3 * self._count_joker_copies("j_burglar")
            self._hands_left = max(self._hands_left, max(1, h_eff - self._hands_played))
        elif bkey == "bl_water" and self._count_joker_copies("j_burglar") == 0:
            _, d_eff = self._effective_hands_discards()
            self._discards_left = max(self._discards_left, max(0, d_eff - self._discards_used))
        for hj in self._jokers:
            hj.hidden = False
        for hc in self._hand:
            hc.hidden = False
            hc.forced_selection = False
        for dc in self._full_deck:
            dc.forced_selection = False
        if bkey == "bl_manacle" and self._state_name == "SELECTING_HAND":
            self._draw_to_hand(exact_cards=1)
        self._apply_blind_debuffs()
        self._sync_bankrupt_at()
        if self._state_name == "SELECTING_HAND" and self._chips >= float(self._blind.chips_needed):
            self._finish_blind_win()

    def _recalc_joker_cost_and_sell(self, j: JokerCard) -> None:
        """Recalculate Joker cost & sell_cost matching Card:set_cost() in card.lua:369-385."""
        jdef = JOKERS.get(j.key, {"cost": 4})
        base_c = int(jdef.get("cost", 4) or 4)
        ed_extra = {"foil": 2, "holo": 3, "polychrome": 5, "negative": 5}.get(j.edition or "", 0)
        eff_cost = 1 if j.rental else self._discounted_cost(base_c + ed_extra, ignore_coupon=True)
        j.cost = eff_cost
        extra_val = int(j.ability.get("extra_value", 0) or 0)
        j.sell_cost = max(1, eff_cost // 2) + extra_val

    def _recalc_consumable_cost_and_sell(self, c: ConsumableCard) -> None:
        """Recalculate Consumable cost & sell_cost matching Card:set_cost() in card.lua:369-385."""
        tbl = PLANETS if c.set == "Planet" else (SPECTRALS if c.set == "Spectral" else TAROTS)
        base_c = int(tbl.get(c.key, {}).get("cost", 3) or 3)
        ed_extra = {"foil": 2, "holo": 3, "polychrome": 5, "negative": 5}.get(c.edition or "", 0)
        if c.set == "Planet" and self._has_joker("j_astronomer"):
            eff_cost = 0
        else:
            eff_cost = self._discounted_cost(base_c + ed_extra, ignore_coupon=True)
        c.cost = eff_cost
        extra_val = int(self._cons_extra_value.get(c.sort_id, 0) or 0)
        c.sell_cost = max(1, eff_cost // 2) + extra_val

    def _has_joker(self, key: str) -> bool:
        return any(not j.debuff and j.key == key for j in self._jokers)

    def _draw_to_hand(
        self,
        max_cards: Optional[int] = None,
        from_play: bool = False,
        exact_cards: Optional[int] = None,
    ) -> None:
        if exact_cards is not None:
            need = max(0, exact_cards)
        else:
            target = self._effective_hand_size()
            need = target - len(self._hand)
            if max_cards is not None:
                need = min(need, max_cards)
        while need > 0 and self._draw_pile:
            c = self._draw_pile.pop(0)
            c.highlighted = False
            c.forced_selection = False
            c.hidden = False
            bkey = self._blind.key if not self._blind.disabled else ""
            if bkey == "bl_house" and self._hands_played == 0 and self._discards_used == 0:
                c.hidden = True
            elif bkey == "bl_wheel" and self._rng.random() < min(1.0, self._prob_mult() / 7.0):
                c.hidden = True
            elif bkey == "bl_mark" and c.is_face(pareidolia=self._has_joker("j_pareidolia"), ignore_debuff=True):
                c.hidden = True
            elif bkey == "bl_fish" and from_play:
                c.hidden = True
            self._hand.append(c)
            need -= 1

        if self._blind.key == "bl_final_bell" and not self._blind.disabled and self._hand:
            if not any(hc.forced_selection for hc in self._hand):
                self._rng.choice(self._hand).forced_selection = True

        self._reindex_areas()

    def _reindex_areas(self) -> None:
        for i, c in enumerate(self._hand, start=1):
            c.index = i
        for i, j in enumerate(self._jokers, start=1):
            j.index = i
        for i, cons in enumerate(self._consumables, start=1):
            cons.index = i

    def _effective_joker_slots(self) -> int:
        return self._joker_slots + sum(1 for j in self._jokers if j.edition == "negative")

    def _effective_consumable_slots(self) -> int:
        return self._consumable_slots + sum(1 for c in self._consumables if c.edition == "negative")

    def _add_joker(
        self,
        key: str,
        edition: Optional[str] = None,
        eternal: bool = False,
        perishable: bool = False,
        perish_tally: Optional[int] = None,
        rental: bool = False,
        ability: Optional[Dict[str, Any]] = None,
        cost: Optional[int] = None,
    ) -> Optional[JokerCard]:
        if len(self._jokers) >= self._effective_joker_slots() and edition != "negative":
            return None
        jdef = JOKERS.get(key, {"name": key, "rarity": 1, "cost": 4})
        ed_extra = {"foil": 2, "holo": 3, "polychrome": 5, "negative": 5}.get(edition or "", 0)
        norm_cost = self._discounted_cost(int(jdef.get("cost", 4) or 4) + ed_extra, ignore_coupon=True)
        c_val = int(cost if cost is not None else (1 if rental else norm_cost))
        sell_val = 1 if rental else max(1, (c_val if c_val > 0 else norm_cost) // 2)
        ab = copy.deepcopy(ability) if ability is not None else _init_joker_ability(key)
        ab.setdefault("extra_value", 0)
        if key == "j_loyalty_card" and "hands_played_at_create" not in ab:
            ab["hands_played_at_create"] = self._total_hands_played
        if key == "j_todo_list" and "to_do_poker_hand" not in ab:
            ab["to_do_poker_hand"] = self._targets.get("to_do_hand") or "Pair"
        sell_val = sell_val + int(ab.get("extra_value", 0) or 0)
        j = JokerCard(
            index=len(self._jokers) + 1,
            sort_id=self._next_id(),
            key=key,
            name=jdef.get("name", key),
            rarity=int(jdef.get("rarity", 1) or 1),
            cost=c_val,
            sell_cost=sell_val,
            edition=edition,
            eternal=eternal,
            perishable=perishable,
            perish_tally=perish_tally,
            rental=rental,
            can_sell=not eternal,
            ability=ab,
        )
        self._jokers.append(j)
        self._jokers_purchased += 1
        if key == "j_chaos" and not j.debuff:
            self._free_rerolls += 1
        self._sync_bankrupt_at()
        self._reindex_areas()
        if key == "j_chicot" and not j.debuff and self._state_name == "SELECTING_HAND" and self._blind.boss and not self._blind.disabled:
            self._disable_active_blind()
        if key == "j_astronomer" and (self._state_name == "SHOP" or self._return_state_after_pack == "SHOP"):
            self._reprice_current_shop()
        return j

    def _sync_swashbuckler_mult(self) -> None:
        total_sell = sum(j.sell_cost for j in self._jokers)
        for j in self._jokers:
            if j.key == "j_swashbuckler":
                j.ability["mult"] = float(total_sell - j.sell_cost)

    def _sync_bankrupt_at(self) -> None:
        credit = sum(1 for j in self._jokers if not j.debuff and j.key == "j_credit_card")
        self._bankrupt_at = -20 * credit
        self._sync_swashbuckler_mult()

    def _can_use_consumable_key(self, key: str, cset: str = "", from_shop: bool = False) -> bool:
        if cset == "Planet" or key in PLANETS or key == "c_black_hole":
            return True
        if key in _TAROT_HIGHLIGHT:
            min_h, _ = _TAROT_HIGHLIGHT[key]
            return len(self._hand) >= min_h
        if key in ("c_immolate", "c_sigil", "c_ouija", "c_familiar", "c_grim", "c_incantation"):
            return len(self._hand) > 0
        if key == "c_fool":
            if not (self._last_tarot_planet and self._last_tarot_planet != "c_fool"):
                return False
            if from_shop:
                return len(self._consumables) < self._effective_consumable_slots()
            return len(self._consumables) <= self._effective_consumable_slots()
        if key in ("c_emperor", "c_high_priestess"):
            if from_shop:
                return len(self._consumables) < self._effective_consumable_slots()
            return True
        if key in ("c_judgement", "c_wraith", "c_soul"):
            return len(self._jokers) < self._effective_joker_slots()
        if key in ("c_wheel_of_fortune", "c_ectoplasm", "c_hex"):
            return any(j.edition is None for j in self._jokers)
        if key == "c_ankh":
            eff_slots = self._effective_joker_slots()
            return len(self._jokers) > 0 and eff_slots > 1 and len(self._jokers) < eff_slots
        return True

    def _add_consumable(self, key: str, edition: Optional[str] = None) -> Optional[ConsumableCard]:
        if len(self._consumables) >= self._effective_consumable_slots() and edition != "negative":
            return None
        if key in PLANETS:
            cset = "Planet"
            cdef = PLANETS[key]
        elif key in SPECTRALS:
            cset = "Spectral"
            cdef = SPECTRALS[key]
        else:
            cset = "Tarot"
            cdef = TAROTS.get(key, {"name": key, "cost": 3})
        min_h, max_h = _TAROT_HIGHLIGHT.get(key, (0, 0))
        ed_extra = {"foil": 2, "holo": 3, "polychrome": 5, "negative": 5}.get(edition or "", 0)
        base_c = int(cdef.get("cost", 3) or 3)
        eff_cost = 0 if (cset == "Planet" and self._has_joker("j_astronomer")) else self._discounted_cost(base_c + ed_extra, ignore_coupon=True)
        c = ConsumableCard(
            index=len(self._consumables) + 1,
            sort_id=self._next_id(),
            key=key,
            set=cset,
            name=cdef["name"],
            cost=eff_cost,
            sell_cost=max(1, eff_cost // 2),
            edition=edition,
            min_highlighted=min_h,
            max_highlighted=max_h,
            can_use=self._can_use_consumable_key(key, cset, from_shop=False),
        )
        self._consumables.append(c)
        self._reindex_areas()
        return c

    def _on_card_added_to_deck(self, count: int = 1) -> None:
        for j in self._jokers:
            if not j.debuff and j.key == "j_hologram":
                j.ability["x_mult"] = round(float(j.ability.get("x_mult", 1.0)) + float(j.ability.get("extra", 0.25)) * count, 4)

    def _on_card_destroyed(self, cards: List[PlayingCard]) -> None:
        if not cards:
            return
        faces = sum(1 for c in cards if c.is_face(pareidolia=self._has_joker("j_pareidolia"), ignore_debuff=True))
        glass_cnt = sum(1 for c in cards if c.enhancement == "m_glass")
        for j in self._jokers:
            if j.debuff:
                continue
            if j.key == "j_caino" and faces > 0:
                j.ability["caino_xmult"] = float(j.ability.get("caino_xmult", 1.0)) + float(j.ability.get("extra", 1.0)) * faces
            elif j.key == "j_glass" and glass_cnt > 0:
                j.ability["x_mult"] = round(float(j.ability.get("x_mult", 1.0)) + 0.75 * glass_cnt, 4)

    def select_blind(self) -> GameState:
        with self._use_rng(f"combat:{self._ante}:{self._round + 1}"):
            return self._select_blind_impl()

    def _select_blind_impl(self) -> GameState:
        slot = self._blind_on_deck
        choice = self._blind_choices[slot]
        bkey = choice["key"]
        bdef = BLINDS.get(bkey, {})
        self._blind = BlindInfo(
            key=bkey,
            name=choice["name"],
            chips_needed=int(choice["chips_needed"]),
            mult=float(bdef.get("mult", 1.0) or 1.0),
            disabled=False,
            boss=(slot == "Boss"),
            debuff=copy.deepcopy(bdef.get("debuff") or {}),
        )
        if bkey == "bl_final_heart":
            self._blind.boss = True
        self._crimson_heart_prepped = False
        self._round += 1
        self._chips = 0.0
        self._hands_played = 0
        self._discards_used = 0
        self._hands_played_this_round = []
        for h in self._hands.values():
            h.played_this_round = 0

        h, d = self._effective_hands_discards()
        # Chicot disables boss blind immediately (only reset 4x/6x target back to 2x, never double The Needle 1x)
        if self._blind.boss and self._has_joker("j_chicot"):
            self._blind.disabled = True
            if bkey in ("bl_wall", "bl_final_vessel"):
                self._blind.chips_needed = int(self._blind_amount(self._ante) * 2)

        if not self._blind.disabled:
            if bkey == "bl_needle":
                h = 1
            elif bkey == "bl_water":
                d = 0

        # Real Balatro 1.0.1o order: Burglar triggers in `setting_blind` AFTER `bl_needle` sets hands=1 (+3 -> 4 hands!)
        burglar_bonus = 3 * self._count_joker_copies("j_burglar")
        if burglar_bonus > 0:
            h += burglar_bonus
            d = 0

        # Juggle tags (+3 hand size for one round -> tracked temporarily)
        while "tag_juggle" in self._tags:
            self._tags.remove("tag_juggle")
            self._temp_hand_size_bonus += 3
        self._hands_left = h
        self._discards_left = d

        # Ceremonial Dagger & Madness triggers (not blocked by Chicot blind disable)
        for j in list(self._jokers):
            if j not in self._jokers or j.debuff:
                continue
            cur_idx = self._jokers.index(j)
            if j.key == "j_ceremonial" and cur_idx + 1 < len(self._jokers):
                vict = self._jokers[cur_idx + 1]
                if not vict.eternal:
                    j.ability["mult"] = float(j.ability.get("mult", 0)) + float(vict.sell_cost) * 2.0
                    self._jokers.remove(vict)
                    self._reindex_areas()
                    self._sync_bankrupt_at()
            elif j.key == "j_madness" and slot != "Boss":
                j.ability["x_mult"] = round(float(j.ability.get("x_mult", 1.0)) + 0.5, 4)
                victs = [o for o in self._jokers if o is not j and not o.eternal]
                if victs:
                    self._jokers.remove(self._rng.choice(victs))
                    self._reindex_areas()
                    self._sync_bankrupt_at()

        # Riff-Raff & Cartomancer & Marble Joker (with Blueprint/Brainstorm copies)
        def _blind_copies(target_key: str) -> int:
            from balatro_ai.engine.scorer import _resolve_blueprint_target
            cnt = 0
            for c_idx, cj in enumerate(self._jokers):
                if cj.hidden or cj.debuff:
                    continue
                if cj.key == target_key:
                    cnt += 1
                elif cj.key in ("j_blueprint", "j_brainstorm"):
                    tgt = _resolve_blueprint_target(self._jokers, c_idx)
                    if tgt is not None and tgt.key == target_key:
                        cnt += 1
            return cnt

        riff_copies = _blind_copies("j_riff_raff")
        for _ in range(2 * riff_copies):
            self._create_random_joker(rarity=1)
        cart_copies = _blind_copies("j_cartomancer")
        for _ in range(cart_copies):
            self._add_random_tarot()
        marble_copies = _blind_copies("j_marble")
        for _ in range(marble_copies):
            sc = self._make_card(self._rng.randint(2, 14), self._rng.choice(SUITS), enhancement="m_stone")
            self._full_deck.append(sc)
            self._on_card_added_to_deck(1)
        cert_copies = _blind_copies("j_certificate")

        if self._blind.key == "bl_final_acorn" and not self._blind.disabled and len(self._jokers) > 0:
            if len(self._jokers) > 1:
                self._rng.shuffle(self._jokers)
                self._reindex_areas()
            for j in self._jokers:
                j.hidden = True

        self._apply_blind_debuffs(crimson_heart_trigger=False)
        self._draw_pile = list(self._full_deck)
        with self._use_rng(f"shuffle:{self._ante}:{self._round}"):
            self._rng.shuffle(self._draw_pile)
        self._hand = []
        self._draw_to_hand(from_play=False)
        for _ in range(cert_copies):
            cc = self._make_card(
                self._rng.randint(2, 14),
                self._rng.choice(SUITS),
                seal=self._rng.choice(["Gold", "Red", "Blue", "Purple"]),
            )
            self._full_deck.append(cc)
            self._hand.append(cc)
            self._on_card_added_to_deck(1)
        if cert_copies:
            self._refresh_card_debuffs()
            self._reindex_areas()
        choice["state"] = "Current"
        self._state_name = "SELECTING_HAND"
        return self.get_state()

    def skip_blind(self) -> GameState:
        slot = self._blind_on_deck
        if slot == "Boss":
            return self.get_state()
        self._skips += 1
        choice = self._blind_choices[slot]
        choice["state"] = "Skipped"
        if slot == "Small":
            self._blind_on_deck = "Big"
            self._blind_choices["Big"]["state"] = "Select"
        elif slot == "Big":
            self._blind_on_deck = "Boss"
            self._blind_choices["Boss"]["state"] = "Select"
        self._state_name = "BLIND_SELECT"
        tag = choice.get("tag_key")
        if tag:
            self._apply_skip_tag(tag, orbital_hand=choice.get("orbital_hand"))
        return self.get_state()

    def _apply_skip_tag(self, tag: str, _from_double: bool = False, orbital_hand: Optional[str] = None) -> None:
        with self._use_rng(f"combat:{self._ante}:{self._round}"):
            self._apply_skip_tag_impl(tag, _from_double=_from_double, orbital_hand=orbital_hand)

    def _apply_skip_tag_impl(self, tag: str, _from_double: bool = False, orbital_hand: Optional[str] = None) -> None:
        pack_tags = _PACK_TAG_TO_BOOSTER
        if tag == "tag_orbital" and (not orbital_hand or orbital_hand not in self._hands):
            vis_hands = [h for h, info in self._hands.items() if info.visible]
            orbital_hand = self._rng.choice(vis_hands) if vis_hands else None
        if not _from_double and tag != "tag_double":
            n_dbl = self._tags.count("tag_double")
            if n_dbl > 0:
                self._tags = [t for t in self._tags if t != "tag_double"]
                if tag in pack_tags:
                    self._open_booster(pack_tags[tag])
                    for _ in range(n_dbl):
                        self._tags.append(tag)
                    return
                for _ in range(1 + n_dbl):
                    self._apply_skip_tag(tag, _from_double=True, orbital_hand=orbital_hand)
                return
        if tag in pack_tags:
            self._open_booster(pack_tags[tag])
        elif tag == "tag_economy":
            self._money += min(40, max(0, self._money))
        elif tag == "tag_handy":
            self._money += max(0, self._total_hands_played)
        elif tag == "tag_garbage":
            self._money += max(0, self._unused_discards)
        elif tag == "tag_skip":
            self._money += 5 * self._skips
        elif tag == "tag_coupon":
            self._tags.append("tag_coupon")
        elif tag == "tag_boss":
            self._reroll_boss_blind()
            self._boss_rerolled = True
        elif tag == "tag_top_up":
            for _ in range(2):
                if len(self._jokers) < self._effective_joker_slots():
                    sj = self._make_shop_joker(len(self._jokers) + 1, forced_rarity=1, apply_stickers=False)
                    self._add_joker(
                        sj.key,
                        edition=sj.edition,
                        eternal=sj.eternal,
                        perishable=sj.perishable,
                        perish_tally=sj.perish_tally,
                        rental=sj.rental,
                        ability=sj.ability,
                        cost=sj.cost,
                    )
        elif tag == "tag_orbital":
            oh = orbital_hand
            if not oh or oh not in self._hands:
                vis_hands = [h for h, info in self._hands.items() if info.visible]
                oh = self._rng.choice(vis_hands) if vis_hands else None
            if oh:
                self._level_hand(oh, 3)
        else:
            self._tags.append(tag)

    def _reroll_boss_blind(self) -> None:
        new_b = self._pick_boss(self._ante)
        bdef = BLINDS.get(new_b, {})
        base = self._blind_amount(self._ante)
        self._blind_choices["Boss"] = {
            "key": new_b,
            "name": bdef.get("name", new_b),
            "state": self._blind_choices["Boss"]["state"],
            "tag_key": None,
            "chips_needed": int(base * float(bdef.get("mult", 2.0) or 2.0)),
        }

    def reroll_boss(self) -> GameState:
        if self._money - 10 < self._bankrupt_at:
            return self.get_state()
        if "v_directors_cut" not in self._vouchers and "v_retcon" not in self._vouchers:
            return self.get_state()
        if self._boss_rerolled and "v_retcon" not in self._vouchers:
            return self.get_state()
        self._money -= 10
        self._reroll_boss_blind()
        self._boss_rerolled = True
        return self.get_state()

    def reorder_jokers(self, order: List[int]) -> None:
        if len(order) == len(self._jokers) and set(order) == set(range(1, len(self._jokers) + 1)):
            self._jokers = [self._jokers[i - 1] for i in order]
            self._reindex_areas()

    def play(self, cards: List[int], joker_order: Optional[List[int]] = None) -> GameState:
        with self._use_rng(f"combat:{self._ante}:{self._round}"):
            return self._play_impl(cards, joker_order)

    def _play_impl(self, cards: List[int], joker_order: Optional[List[int]] = None) -> GameState:
        if joker_order is not None:
            self.reorder_jokers(joker_order)
        idx_set = set(cards)
        played = [self._hand[i - 1] for i in cards if 1 <= i <= len(self._hand)]
        held = [c for c in self._hand if c.index not in idx_set]
        if not played:
            return self.get_state()

        # In Balatro, face-down cards flip face-up as soon as they are played!
        for c in played:
            c.hidden = False

        # Psychic enforces 5 cards; Eye / Mouth hand restrictions
        hname, scoring_cards, poker_hands = evaluate_poker_hand(
            played,
            four_fingers=self._has_joker("j_four_fingers"),
            shortcut=self._has_joker("j_shortcut"),
            smeared=self._has_joker("j_smeared"),
            splash=self._has_joker("j_splash"),
        )
        bkey = self._blind.key if not self._blind.disabled else ""
        not_allowed = False
        if bkey == "bl_psychic" and len(played) < 5:
            not_allowed = True
        elif bkey == "bl_eye" and hname in self._hands_played_this_round:
            not_allowed = True
        elif bkey == "bl_mouth" and self._hands_played_this_round and hname != self._hands_played_this_round[0]:
            not_allowed = True

        pre_play_hands_left = self._hands_left
        pre_play_hands_played = self._hands_played
        pre_play_total_hands_played = self._total_hands_played

        self._hands_left = max(0, self._hands_left - 1)
        self._hands_played += 1
        self._total_hands_played += 1
        for c in played:
            self._played_this_ante_ids.add(c.sort_id)
            c.played_this_ante = True

        boss_triggered = False
        if self._blind.boss and not self._blind.disabled:
            if not_allowed or bkey == "bl_flint":
                boss_triggered = True
            elif bkey in ("bl_club", "bl_goad", "bl_head", "bl_window", "bl_plant", "bl_pillar", "bl_final_leaf") and any(
                c.debuff for c in played
            ):
                boss_triggered = True
            elif bkey == "bl_ox" and hname == self._targets.get("most_played_poker_hand"):
                boss_triggered = True
            elif bkey == "bl_arm" and hname in self._hands and self._hands[hname].level > 1:
                boss_triggered = True
        if bkey == "bl_final_heart" and self._jokers:
            # blind.lua:488-493: Crimson Heart sets prepped in press_play; debuffs on subsequent drawn_to_hand
            self._crimson_heart_prepped = True
        if bkey == "bl_ox" and hname == self._targets.get("most_played_poker_hand"):
            self._money = 0
        if bkey == "bl_tooth":
            self._money -= len(played)

        # Remove played cards upfront so Hook discards and DNA additions mutate the active hand cleanly
        self._hand = list(held)
        if bkey == "bl_hook" and held:
            n_hook = min(2, len(held))
            hook_drop = self._rng.sample(held, n_hook)
            drop_ids = {id(c) for c in hook_drop}
            held = [c for c in held if id(c) not in drop_ids]
            self._hand = [c for c in self._hand if id(c) not in drop_ids]
            self._apply_hook_discard_effects(hook_drop)

        if not not_allowed:
            space_copies = self._count_joker_copies("j_space")
            for _ in range(space_copies):
                if self._rng.random() < min(1.0, self._prob_mult() / 4.0):
                    self._level_hand(hname, 1)

            # Real Balatro 1.0.1o context.before: j_dna clones into hand & deck BEFORE scoring
            # (so Steel / Baron / Shoot the Moon / Hologram / Steel Joker / Stone Joker see the clone on Hand 1!)
            dna_resolved = False
            if pre_play_hands_played == 0 and len(played) == 1:
                dna_copies = self._count_joker_copies("j_dna")
                if dna_copies > 0:
                    dna_resolved = True
                    for _ in range(dna_copies):
                        cp = copy.copy(played[0])
                        cp.sort_id = self._next_id()
                        cp.played_this_ante = False
                        cp.hidden = False
                        self._full_deck.append(cp)
                        self._hand.append(cp)
                        held.append(cp)
                        self._on_card_added_to_deck(1)
                    self._refresh_card_debuffs()
                    self._reindex_areas()

            if any(c.hidden for c in held):
                scoring_held = []
                for c in held:
                    cc = copy.copy(c)
                    cc.hidden = False
                    scoring_held.append(cc)
            else:
                scoring_held = held

            sim_state = self.get_state(_reveal_hidden=True)
            # scorer.py subtracts bl_tooth from sim_state.money; pass pre-tooth equivalent so Bull/Bootstraps see exact post-blind self._money
            sim_state.money = (self._money + len(played)) if bkey == "bl_tooth" else self._money
            sim_state.hands_left = pre_play_hands_left
            sim_state.hands_played = pre_play_hands_played
            sim_state.total_hands_played = pre_play_total_hands_played
            if bkey == "bl_hook":
                sim_state.blind = copy.copy(sim_state.blind)
                sim_state.blind.disabled = True
            # Amber Acorn hides joker identities from UI; also mask resolved j_space/j_dna so score_hand() won't double-count them
            need_mask = any(
                j.hidden or (not j.debuff and (j.key == "j_space" or (dna_resolved and j.key == "j_dna")))
                for j in self._jokers
            )
            if need_mask:
                scoring_jokers = []
                for j in self._jokers:
                    jc = copy.copy(j)
                    jc.hidden = False
                    if not jc.debuff and jc.key == "j_space":
                        jc.key = "_j_space_resolved"
                    elif dna_resolved and not jc.debuff and jc.key == "j_dna":
                        jc.key = "_j_dna_resolved"
                    scoring_jokers.append(jc)
                sim_state.jokers = scoring_jokers
            else:
                scoring_jokers = self._jokers

            has_lucky_scoring = any(not c.debuff and c.is_lucky for c in scoring_cards)
            has_bloodstone = self._count_joker_copies("j_bloodstone") > 0
            has_misprint = self._count_joker_copies("j_misprint") > 0
            has_money_scorer = (
                self._count_joker_copies("j_bull") > 0
                or self._count_joker_copies("j_bootstraps") > 0
            )
            has_rng_money = has_money_scorer and (
                self._count_joker_copies("j_business") > 0
                or self._count_joker_copies("j_reserved_parking") > 0
            )
            sampled_money_info: Optional[Dict[str, int]] = None
            if has_lucky_scoring or has_bloodstone or has_misprint or has_rng_money:
                pts, sampled_money_info = self._score_hand_sampled(
                    sim_state,
                    played,
                    scoring_held,
                    scoring_jokers,
                    hname,
                    scoring_cards,
                    poker_hands,
                    post_blind_money=self._money,
                    boss_triggered=boss_triggered,
                )
            else:
                sr = score_hand(sim_state, played, scoring_held, scoring_jokers)
                if sr.min_score == sr.max_score:
                    pts = float(sr.min_score)
                else:
                    pts, sampled_money_info = self._score_hand_sampled(
                        sim_state,
                        played,
                        scoring_held,
                        scoring_jokers,
                        hname,
                        scoring_cards,
                        poker_hands,
                        post_blind_money=self._money,
                        boss_triggered=boss_triggered,
                    )
            self._chips += pts

            # Glass shatter rolls (1 in 4 per scoring glass card, scaled by Oops)
            p_glass = min(1.0, self._prob_mult() / 4.0)
            shattered_glass = [c for c in scoring_cards if not c.debuff and c.is_glass and self._rng.random() < p_glass]

            # Mutable Joker scaling & counters (context.before / Stage 3-5 state updates)
            self._update_jokers_on_play(played, scoring_cards, hname)
            if hname in self._hands:
                self._hands[hname].visible = True
                self._hands[hname].played += 1
                self._hands[hname].played_this_round += 1
            self._hands_played_this_round.append(hname)
            if bkey == "bl_mouth" and not self._blind.only_hand:
                self._blind.only_hand = hname
            if bkey == "bl_arm" and hname in self._hands and self._hands[hname].level > 1:
                self._level_hand(hname, -1)

            # Lucky money procs + Gold Seal / Business Card / Reserved Parking / Sixth Sense / Glass destroy
            self._apply_play_money_and_deck_effects(
                played,
                scoring_held,
                scoring_cards,
                len(shattered_glass),
                allow_scoring=True,
                sampled_money_info=sampled_money_info,
                shattered_cards=shattered_glass,
            )

            # Stage 5 joker_main Vagabond & Matador left-to-right (Vagabond checks $<=4 AFTER Ox/Tooth/ToDo/card-scoring money!)
            for idx_j, j in enumerate(self._jokers):
                if j.debuff:
                    continue
                if j.key in ("j_vagabond", "j_matador"):
                    tgt_jm: Optional[JokerCard] = j
                elif j.key in ("j_blueprint", "j_brainstorm"):
                    tgt_jm = self._resolve_sim_blueprint_target(idx_j)
                else:
                    tgt_jm = None
                if tgt_jm is None or tgt_jm.debuff:
                    continue
                if tgt_jm.key == "j_vagabond" and self._money <= 4:
                    self._add_random_tarot()
                elif tgt_jm.key == "j_matador" and boss_triggered:
                    self._money += 8
        else:
            if any(c.hidden for c in held):
                scoring_held = []
                for c in held:
                    cc = copy.copy(c)
                    cc.hidden = False
                    scoring_held.append(cc)
            else:
                scoring_held = held
            if bkey == "bl_arm" and hname in self._hands and self._hands[hname].level > 1:
                self._level_hand(hname, -1)
            self._apply_play_money_and_deck_effects(played, scoring_held, [], 0, allow_scoring=False)
            if boss_triggered:
                matador_copies = self._count_joker_copies("j_matador")
                if matador_copies > 0:
                    self._money += 8 * matador_copies

        # Loyalty / Seltzer / Ice Cream consumption (Balatro 1.0.1o state_events.lua:523,1068-1075: runs even on debuffed hands)
        for j in list(self._jokers):
            if j.debuff:
                continue
            if j.key == "j_loyalty_card":
                rem = int(j.ability.get("loyalty_remaining", 5) or 0) - 1
                j.ability["loyalty_remaining"] = 5 if rem < 0 else rem
            elif j.key in ("j_selzer", "j_seltzer"):
                nx = max(0, int(j.ability.get("extra", 10) or 0) - 1)
                j.ability["extra"] = nx
                if nx <= 0:
                    self._jokers.remove(j)
                    self._reindex_areas()
                    self._sync_bankrupt_at()
            elif j.key == "j_ice_cream":
                ex = j.ability.get("extra") if isinstance(j.ability.get("extra"), dict) else {}
                nc = int(ex.get("chips", 100)) - int(ex.get("chip_mod", 5))
                if nc <= 0:
                    self._jokers.remove(j)
                    self._reindex_areas()
                    self._sync_bankrupt_at()
                else:
                    ex["chips"] = nc
                    j.ability["extra"] = ex

        self._reindex_areas()

        if self._chips >= float(self._blind.chips_needed):
            self._finish_blind_win()
        elif self._hands_left <= 0:
            # Mr. Bones save
            bones = next((j for j in self._jokers if not j.debuff and j.key == "j_mr_bones"), None)
            if bones is not None and self._chips >= float(self._blind.chips_needed) * 0.25:
                self._jokers.remove(bones)
                self._reindex_areas()
                self._sync_bankrupt_at()
                self._finish_blind_win(saved_by_bones=True)
            else:
                self._game_over = True
                self._state_name = "GAME_OVER"
        else:
            self._draw_to_hand(exact_cards=3 if bkey == "bl_serpent" else None, from_play=True)
            if bkey == "bl_final_heart" and self._crimson_heart_prepped and not self._blind.disabled:
                self._apply_blind_debuffs(crimson_heart_trigger=True)
            self._crimson_heart_prepped = False
            self._sync_bankrupt_at()
            self._state_name = "SELECTING_HAND"
        return self.get_state()

    def _score_hand_sampled(
        self,
        state: GameState,
        played: List[PlayingCard],
        held: List[PlayingCard],
        jokers: List[JokerCard],
        hand_name: str,
        scoring_hand_in: List[PlayingCard],
        poker_hands: Dict[str, List[List[PlayingCard]]],
        post_blind_money: int,
        boss_triggered: bool = False,
    ) -> Tuple[float, Dict[str, int]]:
        """Exact Balatro 1.0.1o discrete stochastic hand scorer (Bernoulli Lucky/Bloodstone/Business/Parking + discrete Misprint)."""
        n_jokers = len(jokers)
        active_list: List[bool] = [False] * n_jokers
        eff_list: List[Optional[JokerCard]] = [None] * n_jokers
        eff_idx_list: List[int] = list(range(n_jokers))
        joker_obj_to_idx: Dict[int, int] = {id(j): i for i, j in enumerate(jokers)}
        eff_keys: set[str] = set()
        active_keys: set[str] = set()
        for i, j in enumerate(jokers):
            if (not j.hidden) and (not j.debuff):
                active_list[i] = True
                jk_raw = j.key
                active_keys.add(jk_raw)
                if jk_raw in ("j_blueprint", "j_brainstorm"):
                    ej = _resolve_blueprint_target(jokers, i)
                    eff_list[i] = ej
                    if ej is not None:
                        eff_keys.add(ej.key)
                        eff_idx_list[i] = joker_obj_to_idx.get(id(ej), i)
                else:
                    eff_list[i] = j
                    eff_keys.add(jk_raw)

        smeared = "j_smeared" in active_keys
        pareidolia = "j_pareidolia" in active_keys
        prob_normal = self._prob_mult()

        hinfo = state.hands.get(hand_name)
        base_chips = float(hinfo.chips if hinfo else 10)
        base_mult = float(hinfo.mult if hinfo else 1)
        level = int(hinfo.level if hinfo else 1)
        played_total = int(hinfo.played if hinfo else 0)
        played_this_round = int(hinfo.played_this_round if hinfo else 0)

        boss_active = state.effective_blind_active() and state.blind.boss
        bkey = state.blind.key if boss_active else ""

        if state.effective_blind_active() and bkey == "bl_arm" and level > 1:
            l_chips = float(hinfo.l_chips if hinfo else 10)
            l_mult = float(hinfo.l_mult if hinfo else 1)
            base_chips = max(0.0, base_chips - l_chips)
            base_mult = max(1.0, base_mult - l_mult)
            level -= 1

        # Stage 1: context.before (non-mutating temp state; bl_ox / bl_tooth / bl_hook / j_space / j_dna already resolved!)
        joker_temp_mult: Dict[int, float] = {}
        joker_temp_chips: Dict[int, float] = {}
        joker_temp_xmult: Dict[int, float] = {}
        live_money = float(post_blind_money)
        scoring_hand = list(scoring_hand_in)
        vampired_cards: set[int] = set()
        gold_masked_cards: set[int] = set()

        for idx, j in enumerate(jokers):
            if not active_list[idx]:
                continue
            eff_j = eff_list[idx]
            if eff_j is None:
                continue
            is_bp = eff_j is not j
            ab = eff_j.ability
            if not is_bp:
                if eff_j.key == "j_trousers" and (poker_hands.get("Two Pair") or poker_hands.get("Full House")):
                    joker_temp_mult[idx] = float(ab.get("mult", 0)) + float(ab.get("extra", 2))
                elif eff_j.key == "j_square" and len(played) == 4:
                    ex = ab.get("extra", {}) if isinstance(ab.get("extra"), dict) else {}
                    joker_temp_chips[idx] = float(ex.get("chips", 0)) + float(ex.get("chip_mod", 4))
                elif eff_j.key == "j_runner" and poker_hands.get("Straight"):
                    ex = ab.get("extra", {}) if isinstance(ab.get("extra"), dict) else {}
                    joker_temp_chips[idx] = float(ex.get("chips", 0)) + float(ex.get("chip_mod", 15))
                elif eff_j.key == "j_ride_the_bus":
                    has_face = any(c.is_face(pareidolia=pareidolia) for c in scoring_hand)
                    joker_temp_mult[idx] = 0.0 if has_face else float(ab.get("mult", 0)) + float(ab.get("extra", 1))
                elif eff_j.key == "j_obelisk":
                    other_ge = any(
                        k != hand_name and v.visible and v.played >= (played_total + 1)
                        for k, v in state.hands.items()
                    )
                    joker_temp_xmult[idx] = (
                        float(ab.get("x_mult", 1.0)) + float(ab.get("extra", 0.2)) if other_ge else 1.0
                    )
                elif eff_j.key == "j_green_joker":
                    ex = ab.get("extra", {}) if isinstance(ab.get("extra"), dict) else {}
                    joker_temp_mult[idx] = float(ab.get("mult", 0)) + float(ex.get("hand_add", 1))
                elif eff_j.key == "j_vampire":
                    cnt = 0
                    for c in scoring_hand:
                        has_enh = (c.enhancement != "none" and id(c) not in vampired_cards) or (id(c) in gold_masked_cards)
                        if has_enh and not c.debuff:
                            vampired_cards.add(id(c))
                            gold_masked_cards.discard(id(c))
                            cnt += 1
                    if cnt > 0:
                        joker_temp_xmult[idx] = float(ab.get("x_mult", 1.0)) + float(ab.get("extra", 0.1)) * cnt
                elif eff_j.key == "j_midas_mask":
                    for c in scoring_hand:
                        if c.is_face(pareidolia=pareidolia):
                            gold_masked_cards.add(id(c))
                            vampired_cards.discard(id(c))

            if eff_j.key == "j_todo_list":
                if (ab.get("to_do_poker_hand") or state.get_todo_hand()) == hand_name:
                    ex = ab.get("extra", {}) if isinstance(ab.get("extra"), dict) else {}
                    live_money += float(ex.get("dollars", 4))

        # Stage 2: Blind modify_hand (The Flint)
        chips = base_chips
        mult = base_mult
        if state.effective_blind_active() and bkey == "bl_flint":
            mult = max(float(math.floor(mult * 0.5 + 0.5)), 1.0)
            chips = max(float(math.floor(chips * 0.5 + 0.5)), 0.0)

        hiker_bonus: Dict[int, float] = {}
        wee_extra_chips: Dict[int, float] = {}
        lucky_cat_extra: Dict[int, float] = {}
        lucky_dollars = 0
        lucky_triggers = 0
        biz_dollars = 0
        parking_dollars = 0

        first_face_id: Optional[int] = None
        for c in scoring_hand:
            if c.is_face(pareidolia=pareidolia):
                first_face_id = id(c)
                break

        # Stage 3: Played scoring cards left-to-right with exact Bernoulli sampling
        for sc_idx, card in enumerate(scoring_hand):
            if card.debuff:
                continue
            eff_enh = card.enhancement
            if id(card) in vampired_cards:
                eff_enh = "none"
            elif id(card) in gold_masked_cards:
                eff_enh = "m_gold"
            card_has_rank = (eff_enh != "m_stone") and (not card.hidden)

            reps = 1 + (1 if card.seal == "Red" else 0)
            for j_idx in range(n_jokers):
                if not active_list[j_idx]:
                    continue
                eff_j = eff_list[j_idx]
                if eff_j is None:
                    continue
                ab = eff_j.ability
                if eff_j.key == "j_sock_and_buskin" and card.is_face(pareidolia=pareidolia):
                    reps += int(ab.get("extra", 1) or 1)
                elif eff_j.key == "j_hanging_chad" and sc_idx == 0:
                    reps += int(ab.get("extra", 2) or 2)
                elif eff_j.key == "j_dusk" and state.hands_left <= 1:
                    reps += int(ab.get("extra", 1) or 1)
                elif eff_j.key in ("j_selzer", "j_seltzer"):
                    ex_sz = ab.get("extra")
                    if int(1 if ex_sz is None else (ex_sz.get("hands", 1) if isinstance(ex_sz, dict) else ex_sz)) > 0:
                        reps += 1
                elif eff_j.key == "j_hack" and card_has_rank and card.rank_id in (2, 3, 4, 5):
                    reps += int(ab.get("extra", 1) or 1)

            for _ in range(reps):
                c_base = 0 if eff_enh == "m_stone" else card.base_chips
                chips += c_base + ENHANCEMENT_BONUS_CHIPS.get(eff_enh, 0) + card.bonus_chips + hiker_bonus.get(id(card), 0.0)

                if eff_enh == "m_lucky":
                    p_m = min(1.0, prob_normal / 5.0)
                    p_d = min(1.0, prob_normal / 15.0)
                    m_hit = self._rng.random() < p_m
                    d_hit = self._rng.random() < p_d
                    if m_hit:
                        mult += 20.0
                    if d_hit:
                        live_money += 20.0
                        lucky_dollars += 20
                    if m_hit or d_hit:
                        lucky_triggers += 1
                        for lc_idx, lc_j in enumerate(jokers):
                            if active_list[lc_idx] and lc_j.key == "j_lucky_cat":
                                lucky_cat_extra[lc_idx] = (
                                    lucky_cat_extra.get(lc_idx, 0.0)
                                    + float(lc_j.ability.get("extra", 0.25) or 0.25)
                                )
                else:
                    mult += ENHANCEMENT_MULT.get(eff_enh, 0)

                if eff_enh in ENHANCEMENT_X_MULT:
                    mult *= ENHANCEMENT_X_MULT[eff_enh]
                if card.seal == "Gold":
                    live_money += 3.0
                if card.edition == "foil":
                    chips += 50.0
                elif card.edition == "holo":
                    mult += 10.0
                elif card.edition == "polychrome":
                    mult *= 1.5

                for j_idx in range(n_jokers):
                    if not active_list[j_idx]:
                        continue
                    eff_j = eff_list[j_idx]
                    if eff_j is None:
                        continue
                    is_bp = eff_j is not jokers[j_idx]
                    ab = eff_j.ability
                    jk = eff_j.key

                    if jk == "j_hiker":
                        hiker_bonus[id(card)] = hiker_bonus.get(id(card), 0.0) + float(ab.get("extra", 5))
                    elif jk == "j_wee" and not is_bp and card_has_rank and card.rank_id == 2:
                        ex = ab.get("extra", {}) if isinstance(ab.get("extra"), dict) else {}
                        wee_extra_chips[j_idx] = wee_extra_chips.get(j_idx, 0.0) + float(ex.get("chip_mod", 8))
                    elif jk == "j_photograph" and id(card) == first_face_id:
                        mult *= float(ab.get("extra", 2))
                    elif jk == "j_idol":
                        ir = state.targets.get("idol_rank")
                        isuit = state.targets.get("idol_suit")
                        if ir and isuit and card_has_rank and card.rank == ir and card.is_suit(isuit, smeared=smeared):
                            mult *= float(ab.get("extra", 2))
                    elif jk == "j_scary_face" and card.is_face(pareidolia=pareidolia):
                        chips += float(ab.get("extra", 30))
                    elif jk == "j_smiley" and card.is_face(pareidolia=pareidolia):
                        mult += float(ab.get("extra", 5))
                    elif jk == "j_ticket" and eff_enh == "m_gold":
                        live_money += float(ab.get("extra", 4))
                    elif jk == "j_scholar" and card_has_rank and card.rank_id == 14:
                        ex = ab.get("extra", {}) if isinstance(ab.get("extra"), dict) else {}
                        chips += float(ex.get("chips", 20))
                        mult += float(ex.get("mult", 4))
                    elif jk == "j_walkie_talkie" and card_has_rank and card.rank_id in (4, 10):
                        ex = ab.get("extra", {}) if isinstance(ab.get("extra"), dict) else {}
                        chips += float(ex.get("chips", 10))
                        mult += float(ex.get("mult", 4))
                    elif jk == "j_business" and card.is_face(pareidolia=pareidolia):
                        odds = float(ab.get("extra", 2) or 2)
                        if self._rng.random() < min(1.0, prob_normal / odds):
                            live_money += 2.0
                            biz_dollars += 2
                    elif jk == "j_fibonacci" and card_has_rank and card.rank_id in (2, 3, 5, 8, 14):
                        mult += float(ab.get("extra", 8))
                    elif jk == "j_even_steven" and card_has_rank and 2 <= card.rank_id <= 10 and card.rank_id % 2 == 0:
                        mult += float(ab.get("extra", 4))
                    elif jk == "j_odd_todd" and card_has_rank and ((2 <= card.rank_id <= 10 and card.rank_id % 2 == 1) or card.rank_id == 14):
                        chips += float(ab.get("extra", 31))
                    elif jk in _SUIT_JOKER_MAP:
                        ex = ab.get("extra", {}) if isinstance(ab.get("extra"), dict) else {}
                        suit_target = ex.get("suit") or _SUIT_JOKER_MAP[jk]
                        if card.is_suit(suit_target, smeared=smeared):
                            mult += float(ex.get("s_mult", 3))
                    elif jk == "j_rough_gem" and card.is_suit("Diamonds", smeared=smeared):
                        live_money += float(ab.get("extra", 1))
                    elif jk == "j_onyx_agate" and card.is_suit("Clubs", smeared=smeared):
                        mult += float(ab.get("extra", 7))
                    elif jk == "j_arrowhead" and card.is_suit("Spades", smeared=smeared):
                        chips += float(ab.get("extra", 50))
                    elif jk == "j_bloodstone" and card.is_suit("Hearts", smeared=smeared):
                        ex = ab.get("extra", {}) if isinstance(ab.get("extra"), dict) else {}
                        odds = float(ex.get("odds", 2) or 2)
                        xm = float(ex.get("Xmult", 1.5))
                        if self._rng.random() < min(1.0, prob_normal / odds):
                            mult *= xm
                    elif jk == "j_ancient":
                        asuit = state.targets.get("ancient_suit")
                        if asuit and card.is_suit(asuit, smeared=smeared):
                            mult *= float(ab.get("extra", 1.5))
                    elif jk == "j_triboulet" and card_has_rank and card.rank_id in (12, 13):
                        mult *= float(ab.get("extra", 2))

        # Stage 4: Held-in-hand cards left-to-right with retriggers
        has_stm_ctx = "j_shoot_the_moon" in active_keys
        has_baron_ctx = "j_baron" in active_keys
        has_rf_ctx = "j_raised_fist" in active_keys
        has_rp_ctx = "j_reserved_parking" in active_keys
        raised_fist_id: Optional[int] = None
        raised_nominal = 0
        best_id_val = 15
        for hc in held:
            if not hc.is_stone and hc.rank_id <= best_id_val:
                best_id_val = hc.rank_id
                raised_nominal = hc.base_chips
                raised_fist_id = id(hc)

        for hc in held:
            hc_steel = (not hc.debuff and hc.enhancement == "m_steel")
            has_effect = (
                hc_steel
                or (not hc.is_stone and hc.rank_id == 13 and has_baron_ctx)
                or (not hc.is_stone and hc.rank_id == 12 and has_stm_ctx)
                or (id(hc) == raised_fist_id and has_rf_ctx)
                or (has_rp_ctx and hc.is_face(pareidolia=pareidolia))
            )
            reps = 1 + (1 if (not hc.debuff and hc.seal == "Red") else 0)
            if has_effect and "j_mime" in eff_keys:
                for j_idx in range(n_jokers):
                    if active_list[j_idx]:
                        eff_j = eff_list[j_idx]
                        if eff_j is not None and eff_j.key == "j_mime":
                            reps += int(eff_j.ability.get("extra", 1) or 1)
            for _ in range(reps):
                if hc_steel:
                    mult *= 1.5
                if not hc.debuff:
                    for j_idx in range(n_jokers):
                        if not active_list[j_idx]:
                            continue
                        eff_j = eff_list[j_idx]
                        if eff_j is None:
                            continue
                        ab = eff_j.ability
                        if eff_j.key == "j_shoot_the_moon" and not hc.is_stone and hc.rank_id == 12:
                            mult += 13.0
                        elif eff_j.key == "j_baron" and not hc.is_stone and hc.rank_id == 13:
                            mult *= float(ab.get("extra", 1.5))
                        elif eff_j.key == "j_raised_fist" and id(hc) == raised_fist_id:
                            mult += 2.0 * float(raised_nominal)
                        elif eff_j.key == "j_reserved_parking" and hc.is_face(pareidolia=pareidolia):
                            ex = ab.get("extra", {}) if isinstance(ab.get("extra"), dict) else {}
                            odds = float(ex.get("odds", 2) or 2)
                            dol = int(ex.get("dollars", 1) or 1)
                            if self._rng.random() < min(1.0, prob_normal / odds):
                                live_money += float(dol)
                                parking_dollars += dol

        # Stage 5: Jokers + Observatory left-to-right
        total_sell_cost = sum(j.sell_cost for j in jokers if not j.hidden)
        joker_count = len(jokers)
        stencil_slots = (state.joker_slots - len(jokers)) + sum(
            1 for j in jokers if not j.hidden and j.key == "j_stencil"
        )
        remaining_deck_count = len(state.remaining_deck)
        full_deck_count = len(state.full_deck) if state.full_deck else state.starting_deck_size
        stone_tally = sum(1 for c in state.full_deck if c.enhancement == "m_stone") if "j_stone" in eff_keys else 0
        steel_tally = sum(1 for c in state.full_deck if c.enhancement == "m_steel") if "j_steel_joker" in eff_keys else 0
        enhanced_tally = sum(1 for c in state.full_deck if c.enhancement != "none") if "j_drivers_license" in eff_keys else 0
        baseball_triggers: List[Tuple[JokerCard, JokerCard]] = []
        if "j_baseball" in eff_keys:
            for bj_idx, bj in enumerate(jokers):
                if active_list[bj_idx]:
                    beff = eff_list[bj_idx]
                    if beff is not None and beff.key == "j_baseball":
                        baseball_triggers.append((bj, beff))

        for j_idx, j in enumerate(jokers):
            if not j.debuff:
                if j.edition == "foil":
                    chips += 50.0
                elif j.edition == "holo":
                    mult += 10.0

            if active_list[j_idx]:
                eff_j = eff_list[j_idx]
                eff_idx = eff_idx_list[j_idx]
                if eff_j is not None:
                    ab = eff_j.ability
                    jk = eff_j.key
                    add_c = 0.0
                    add_m = 0.0
                    mul_x = 1.0

                    if jk == "j_loyalty_card":
                        ex = ab.get("extra", {}) if isinstance(ab.get("extra"), dict) else {}
                        if ab.get("loyalty_remaining") is not None:
                            if int(ab.get("loyalty_remaining")) == 0:
                                mul_x = float(ex.get("Xmult", 4))
                        else:
                            every = int(ex.get("every", 5) or 5)
                            at_create = int(ab.get("hands_played_at_create", 0) or 0)
                            rem = (every - 1 - (state.total_hands_played - at_create)) % (every + 1)
                            if rem == every:
                                mul_x = float(ex.get("Xmult", 4))
                    elif jk == "j_stencil":
                        if stencil_slots > 1:
                            mul_x = float(stencil_slots)
                    elif jk == "j_seeing_double":
                        sd_suits = {"Hearts": 0, "Diamonds": 0, "Spades": 0, "Clubs": 0}
                        for c in scoring_hand:
                            if not c.is_wild:
                                for s_nm in ("Hearts", "Diamonds", "Spades", "Clubs"):
                                    if c.is_suit(s_nm, smeared=smeared) and sd_suits[s_nm] == 0:
                                        sd_suits[s_nm] += 1
                                        break
                        for c in scoring_hand:
                            if c.is_wild and not c.debuff:
                                for s_nm in ("Clubs", "Diamonds", "Spades", "Hearts"):
                                    if c.is_suit(s_nm, smeared=smeared) and sd_suits[s_nm] == 0:
                                        sd_suits[s_nm] += 1
                                        break
                        if sd_suits["Clubs"] > 0 and (sd_suits["Hearts"] > 0 or sd_suits["Diamonds"] > 0 or sd_suits["Spades"] > 0):
                            mul_x = float(ab.get("extra", 2))
                    elif jk == "j_flower_pot":
                        suits_seen = {"Hearts": 0, "Diamonds": 0, "Spades": 0, "Clubs": 0}
                        for c in scoring_hand:
                            if not c.is_wild:
                                for s_nm in _ALL_SUITS:
                                    if c.is_suit(s_nm, smeared=smeared, ignore_debuff=True) and suits_seen[s_nm] == 0:
                                        suits_seen[s_nm] += 1
                                        break
                        for c in scoring_hand:
                            if c.is_wild and not c.debuff:
                                for s_nm in _ALL_SUITS:
                                    if suits_seen[s_nm] == 0:
                                        suits_seen[s_nm] += 1
                                        break
                        if all(v > 0 for v in suits_seen.values()):
                            mul_x = float(ab.get("extra", 3))
                    elif jk == "j_matador":
                        if boss_triggered:
                            live_money += float(ab.get("extra", 8))
                    elif jk == "j_wee":
                        ex = ab.get("extra", {}) if isinstance(ab.get("extra"), dict) else {}
                        add_c = float(ex.get("chips", 0)) + wee_extra_chips.get(eff_idx, 0.0)
                    elif jk == "j_castle":
                        ex = ab.get("extra", {}) if isinstance(ab.get("extra"), dict) else {}
                        add_c = float(ex.get("chips", 0))
                    elif jk == "j_blue_joker":
                        add_c = float(ab.get("extra", 2)) * remaining_deck_count
                    elif jk == "j_erosion":
                        diff = state.starting_deck_size - full_deck_count
                        if diff > 0:
                            add_m = float(ab.get("extra", 4)) * diff
                    elif jk in ("j_square", "j_runner"):
                        ex = ab.get("extra", {}) if isinstance(ab.get("extra"), dict) else {}
                        add_c = joker_temp_chips.get(eff_idx, float(ex.get("chips", 0)))
                    elif jk == "j_ice_cream":
                        ex = ab.get("extra", {}) if isinstance(ab.get("extra"), dict) else {}
                        add_c = float(ex.get("chips", 0))
                    elif jk == "j_stone":
                        st_cnt = float(stone_tally) if state.full_deck else float(ab.get("stone_tally") or 0)
                        add_c = float(ab.get("extra", 25)) * st_cnt
                    elif jk == "j_steel_joker":
                        st_tally = float(steel_tally) if state.full_deck else float(ab.get("steel_tally") or 0)
                        if st_tally > 0:
                            mul_x = 1.0 + float(ab.get("extra", 0.2)) * st_tally
                    elif jk == "j_bull":
                        if live_money > 0:
                            add_c = float(ab.get("extra", 2)) * max(0.0, live_money)
                    elif jk == "j_drivers_license":
                        dt = enhanced_tally if state.full_deck else int(ab.get("driver_tally") or 0)
                        if dt >= 16:
                            mul_x = float(ab.get("extra", 3))
                    elif jk == "j_blackboard":
                        if all(
                            (not hc.hidden)
                            and (
                                hc.is_suit("Clubs", smeared=smeared, ignore_debuff=True)
                                or hc.is_suit("Spades", smeared=smeared, ignore_debuff=True)
                            )
                            for hc in held
                        ):
                            mul_x = float(ab.get("extra", 3))
                    elif jk == "j_swashbuckler":
                        sw_mult = float(ab.get("mult", 0))
                        if sw_mult == 0 and total_sell_cost > eff_j.sell_cost:
                            sw_mult = float(total_sell_cost - eff_j.sell_cost)
                        add_m = sw_mult
                    elif jk in ("j_joker", "j_popcorn", "j_flash", "j_red_card", "j_ceremonial"):
                        add_m = float(ab.get("mult", 0))
                    elif jk in ("j_trousers", "j_ride_the_bus", "j_green_joker"):
                        add_m = joker_temp_mult.get(eff_idx, float(ab.get("mult", 0)))
                    elif jk == "j_fortune_teller":
                        if state.tarots_used > 0:
                            add_m = float(state.tarots_used)
                    elif jk == "j_gros_michel":
                        ex = ab.get("extra", {}) if isinstance(ab.get("extra"), dict) else {}
                        add_m = float(ex.get("mult", 15))
                    elif jk == "j_cavendish":
                        ex = ab.get("extra", {}) if isinstance(ab.get("extra"), dict) else {}
                        mul_x = float(ex.get("Xmult", 3))
                    elif jk == "j_card_sharp":
                        if played_this_round >= 1:
                            ex = ab.get("extra", {}) if isinstance(ab.get("extra"), dict) else {}
                            mul_x = float(ex.get("Xmult", 3))
                    elif jk == "j_bootstraps":
                        ex = ab.get("extra", {}) if isinstance(ab.get("extra"), dict) else {}
                        dol = float(ex.get("dollars", 5) or 5)
                        steps = math.floor(live_money / dol)
                        if steps >= 1:
                            add_m = float(ex.get("mult", 2)) * steps
                    elif jk == "j_caino":
                        cx = float(ab.get("caino_xmult", 1.0))
                        if cx > 1.0:
                            mul_x = cx
                    elif jk == "j_abstract":
                        add_m = float(ab.get("extra", 3)) * joker_count
                    elif jk == "j_acrobat":
                        if state.hands_left <= 1:
                            mul_x = float(ab.get("extra", 3))
                    elif jk == "j_mystic_summit":
                        ex = ab.get("extra", {}) if isinstance(ab.get("extra"), dict) else {}
                        if state.discards_left == int(ex.get("d_remaining", 0)):
                            add_m = float(ex.get("mult", 15))
                    elif jk == "j_misprint":
                        ex = ab.get("extra", {}) if isinstance(ab.get("extra"), dict) else {}
                        mn = int(ex.get("min", 0) or 0)
                        mx = int(ex.get("max", 23) if ex.get("max") is not None else 23)
                        add_m = float(self._rng.randint(mn, mx))
                    elif jk == "j_banner" and state.discards_left > 0:
                        add_c = float(ab.get("extra", 30)) * state.discards_left
                    elif jk == "j_stuntman":
                        ex = ab.get("extra", {}) if isinstance(ab.get("extra"), dict) else {}
                        add_c = float(ex.get("chip_mod", 250))
                    elif jk == "j_supernova":
                        add_m = float(played_total + 1)
                    elif jk == "j_half" and len(played) <= int(
                        (ab.get("extra", {}) if isinstance(ab.get("extra"), dict) else {}).get("size", 3)
                    ):
                        ex = ab.get("extra", {}) if isinstance(ab.get("extra"), dict) else {}
                        add_m = float(ex.get("mult", 20))
                    elif jk == "j_throwback":
                        ex_raw = ab.get("extra", 0.25)
                        ex_v = float(ex_raw or 0.25) if not isinstance(ex_raw, dict) else 0.25
                        xm = max(float(ab.get("x_mult", 1.0)), 1.0 + ex_v * float(state.skips))
                        if xm > 1.0:
                            mul_x = xm
                    else:
                        ab_type = ab.get("type", "")
                        if jk in _HAND_XM_MAP and not ab_type:
                            ab_type = _HAND_XM_MAP[jk][0]
                        if jk in ("j_obelisk", "j_vampire"):
                            xm = joker_temp_xmult.get(eff_idx, float(ab.get("x_mult", 1.0)))
                        elif jk == "j_lucky_cat":
                            xm = float(ab.get("x_mult", 1.0)) + lucky_cat_extra.get(eff_idx, 0.0)
                        elif jk == "j_ramen":
                            raw_rm = ab.get("x_mult")
                            if raw_rm is None:
                                raw_rm = ab.get("Xmult", 2.0)
                            xm = max(1.0, float(raw_rm))
                        else:
                            xm = float(ab.get("x_mult") or 1.0)
                            if xm <= 1.0 and jk in _HAND_XM_MAP:
                                ex_xm = ab.get("extra")
                                xm = float(ex_xm) if isinstance(ex_xm, (int, float)) and float(ex_xm) > 1.0 else _HAND_XM_MAP[jk][1]
                        if xm > 1.0 and (ab_type == "" or poker_hands.get(ab_type)):
                            mul_x = xm
                        tm = float(ab.get("t_mult", 0))
                        if tm > 0 and ab_type and poker_hands.get(ab_type):
                            add_m = tm
                        tc = float(ab.get("t_chips", 0))
                        if tc > 0 and ab_type and poker_hands.get(ab_type):
                            add_c = tc

                    mult += add_m
                    chips += add_c
                    mult *= mul_x

            if not j.hidden and j.rarity == 2:
                for bc_src, bc_eff in baseball_triggers:
                    if bc_src is not j:
                        mult *= float(bc_eff.ability.get("extra", 1.5))

            if not j.debuff and j.edition == "polychrome":
                mult *= 1.5

        if state.has_voucher("v_observatory"):
            for cons in state.consumables:
                if cons.set == "Planet" and _PLANET_TO_HAND.get(cons.key) == hand_name:
                    mult *= 1.5

        if state.deck == "b_plasma":
            avg = (chips + mult) / 2.0
            chips = avg
            mult = avg

        return float(math.floor(chips * mult)), {
            "lucky_dollars": lucky_dollars,
            "lucky_triggers": lucky_triggers,
            "biz_dollars": biz_dollars,
            "parking_dollars": parking_dollars,
        }

    def _scoring_card_reps(self, sc_idx: int, card: PlayingCard, is_last_hand: bool) -> int:
        if card.debuff:
            return 0
        parei = self._has_joker("j_pareidolia")
        reps = 1 + (1 if card.seal == "Red" else 0)
        if sc_idx == 0:
            reps += 2 * self._count_joker_copies("j_hanging_chad")
        if card.is_face(pareidolia=parei):
            reps += self._count_joker_copies("j_sock_and_buskin")
        if not card.is_stone and card.rank_id in (2, 3, 4, 5):
            reps += self._count_joker_copies("j_hack")
        if is_last_hand:
            reps += self._count_joker_copies("j_dusk")
        reps += self._count_joker_copies("j_selzer") + self._count_joker_copies("j_seltzer")
        return reps

    def _update_jokers_on_play(self, played: List[PlayingCard], scoring: List[PlayingCard], hname: str) -> None:
        parei = self._has_joker("j_pareidolia")
        any_face_scoring = any(c.is_face(pareidolia=parei) for c in scoring)
        for j in list(self._jokers):
            if j.debuff:
                continue
            k = j.key
            if k == "j_green_joker":
                j.ability["mult"] = float(j.ability.get("mult", 0)) + 1.0
            elif k == "j_ride_the_bus":
                j.ability["mult"] = 0.0 if any_face_scoring else float(j.ability.get("mult", 0)) + 1.0
            elif k == "j_square" and len(played) == 4:
                ex = j.ability.get("extra") if isinstance(j.ability.get("extra"), dict) else {}
                ex["chips"] = float(ex.get("chips", 0)) + 4.0
                j.ability["extra"] = ex
            elif k == "j_runner" and "Straight" in hname:
                ex = j.ability.get("extra") if isinstance(j.ability.get("extra"), dict) else {}
                ex["chips"] = float(ex.get("chips", 0)) + 15.0
                j.ability["extra"] = ex
            elif k == "j_trousers" and hname in ("Two Pair", "Full House", "Flush House"):
                j.ability["mult"] = float(j.ability.get("mult", 0)) + 2.0
            elif k == "j_obelisk":
                cur_after = self._hands.get(hname, HandInfo(hname)).played + 1
                other_ge = any(h.played >= cur_after for hn, h in self._hands.items() if hn != hname)
                if other_ge:
                    j.ability["x_mult"] = round(float(j.ability.get("x_mult", 1.0)) + 0.2, 4)
                else:
                    j.ability["x_mult"] = 1.0
            elif k == "j_wee":
                is_last = self._hands_left == 0
                two_triggers = sum(
                    self._scoring_card_reps(idx_s, c, is_last_hand=is_last)
                    for idx_s, c in enumerate(scoring)
                    if not c.debuff and c.rank_id == 2
                )
                if two_triggers:
                    ex = j.ability.get("extra") if isinstance(j.ability.get("extra"), dict) else {}
                    ex["chips"] = float(ex.get("chips", 0)) + 8.0 * two_triggers
                    j.ability["extra"] = ex
            elif k == "j_vampire":
                drained = 0
                for c in scoring:
                    if not c.debuff and c.enhancement != "none":
                        c.enhancement = "none"
                        drained += 1
                if drained:
                    j.ability["x_mult"] = round(float(j.ability.get("x_mult", 1.0)) + 0.1 * drained, 4)
            elif k == "j_midas_mask":
                for c in scoring:
                    if not c.debuff and c.is_face(pareidolia=parei):
                        c.enhancement = "m_gold"
        super_copies = self._count_joker_copies("j_superposition")
        if (
            super_copies > 0
            and ("Straight" in hname or hname == "Royal Flush")
            and any(not c.is_stone and c.rank_id == 14 for c in played)
        ):
            for _ in range(super_copies):
                if len(self._consumables) < self._effective_consumable_slots():
                    used_c = self._used_consumable_keys()
                    pool_t = [k for k in TAROT_KEYS if k not in used_c] or TAROT_KEYS
                    self._add_consumable(self._rng.choice(pool_t))
        seance_copies = self._count_joker_copies("j_seance")
        if seance_copies > 0 and hname in ("Straight Flush", "Royal Flush"):
            for _ in range(seance_copies):
                if len(self._consumables) < self._effective_consumable_slots():
                    used_c = self._used_consumable_keys()
                    pool_s = [k for k in SPECTRAL_KEYS if k not in used_c and k not in ("c_soul", "c_black_hole")] or [
                        k for k in SPECTRAL_KEYS if k not in ("c_soul", "c_black_hole")
                    ]
                    self._add_consumable(self._rng.choice(pool_s))
        todo_hits = 0
        for idx_j, j in enumerate(self._jokers):
            if j.debuff:
                continue
            if j.key == "j_todo_list":
                tgt_j: Optional[JokerCard] = j
            elif j.key in ("j_blueprint", "j_brainstorm"):
                tgt_j = self._resolve_sim_blueprint_target(idx_j)
            else:
                tgt_j = None
            if tgt_j is not None and not tgt_j.debuff and tgt_j.key == "j_todo_list":
                want_hand = tgt_j.ability.get("to_do_poker_hand") or self._targets.get("to_do_hand")
                if want_hand == hname:
                    todo_hits += 1
        if todo_hits > 0:
            self._money += 4 * todo_hits

    def _apply_play_money_and_deck_effects(
        self,
        played: List[PlayingCard],
        held: List[PlayingCard],
        scoring: List[PlayingCard],
        glass_shat: int,
        allow_scoring: bool = True,
        sampled_money_info: Optional[Dict[str, int]] = None,
        shattered_cards: Optional[List[PlayingCard]] = None,
    ) -> None:
        p_mult = self._prob_mult()
        hiker_copies = self._count_joker_copies("j_hiker")
        has_biz = self._count_joker_copies("j_business")
        has_parking = self._count_joker_copies("j_reserved_parking")
        rough_copies = self._count_joker_copies("j_rough_gem")
        ticket_copies = self._count_joker_copies("j_ticket")
        eight_ball_copies = self._count_joker_copies("j_8_ball")
        smeared_on = self._has_joker("j_smeared")
        parei = self._has_joker("j_pareidolia")
        lucky_cat_jokers = [j for j in self._jokers if not j.debuff and j.key == "j_lucky_cat"]

        destroyed: List[PlayingCard] = []
        if shattered_cards is not None:
            destroyed.extend(shattered_cards)
        else:
            glass_cands = [c for c in scoring if not c.debuff and c.is_glass]
            if glass_shat > 0 and glass_cands:
                destroyed.extend(glass_cands[:glass_shat])
        if (
            allow_scoring
            and self._hands_played == 1
            and len(played) == 1
            and not played[0].is_stone
            and played[0].rank_id == 6
            and self._has_joker("j_sixth_sense")
        ):
            if played[0] not in destroyed:
                destroyed.append(played[0])
            if len(self._consumables) < self._effective_consumable_slots():
                used_c = self._used_consumable_keys()
                pool_s = [k for k in SPECTRAL_KEYS if k not in used_c and k not in ("c_soul", "c_black_hole")] or [
                    k for k in SPECTRAL_KEYS if k not in ("c_soul", "c_black_hole")
                ]
                self._add_consumable(self._rng.choice(pool_s))
        self._destroy_cards(destroyed)

        is_last_play = self._hands_left == 0
        for idx_s, c in enumerate(scoring):
            if c.debuff:
                continue
            reps = self._scoring_card_reps(idx_s, c, is_last_hand=is_last_play)
            if hiker_copies > 0:
                c.bonus_chips += 5 * reps * hiker_copies
            if eight_ball_copies > 0 and not c.is_stone and c.rank_id == 8:
                for _ in range(reps * eight_ball_copies):
                    if len(self._consumables) < self._effective_consumable_slots() and self._rng.random() < min(
                        1.0, p_mult / 4.0
                    ):
                        used_c = self._used_consumable_keys()
                        pool_t = [k for k in TAROT_KEYS if k not in used_c] or TAROT_KEYS
                        self._add_consumable(self._rng.choice(pool_t))
            if c.seal == "Gold":
                self._money += 3 * reps
            if rough_copies > 0 and c.is_suit("Diamonds", smeared=smeared_on):
                self._money += 1 * reps * rough_copies
            if ticket_copies > 0 and c.is_gold:
                self._money += 4 * reps * ticket_copies
            if sampled_money_info is None:
                if c.is_lucky:
                    for _ in range(reps):
                        # Balatro 1.0.1o card.lua:988,1076,3076: independent +20 Mult (1/5) & +$20 (1/15), scales ALL Lucky Cat copies once if either hits
                        m_hit = self._rng.random() < min(1.0, p_mult / 5.0)
                        d_hit = self._rng.random() < min(1.0, p_mult / 15.0)
                        if d_hit:
                            self._money += 20
                        if (m_hit or d_hit) and lucky_cat_jokers:
                            for lcj in lucky_cat_jokers:
                                lcj.ability["x_mult"] = round(
                                    float(lcj.ability.get("x_mult", 1.0)) + float(lcj.ability.get("extra", 0.25) or 0.25),
                                    4,
                                )
                if has_biz > 0 and c.is_face(pareidolia=parei):
                    for _ in range(reps * has_biz):
                        if self._rng.random() < min(1.0, p_mult / 2.0):
                            self._money += 2

        if sampled_money_info is not None:
            self._money += int(sampled_money_info.get("lucky_dollars", 0))
            self._money += int(sampled_money_info.get("biz_dollars", 0))
            self._money += int(sampled_money_info.get("parking_dollars", 0))
            lt_cnt = int(sampled_money_info.get("lucky_triggers", 0))
            if lt_cnt > 0 and lucky_cat_jokers:
                for lcj in lucky_cat_jokers:
                    lcj.ability["x_mult"] = round(
                        float(lcj.ability.get("x_mult", 1.0)) + float(lcj.ability.get("extra", 0.25) or 0.25) * lt_cnt,
                        4,
                    )
        elif has_parking > 0:
            mime_r = self._count_joker_copies("j_mime")
            for hc in held:
                if not hc.debuff and hc.is_face(pareidolia=parei):
                    h_reps = (1 + (1 if hc.seal == "Red" else 0) + mime_r) * has_parking
                    for _ in range(h_reps):
                        if self._rng.random() < min(1.0, p_mult / 2.0):
                            self._money += 1

    def _destroy_cards(self, cards: List[PlayingCard]) -> None:
        if not cards:
            return
        ids = {id(c) for c in cards}
        self._on_card_destroyed(cards)
        self._full_deck = [c for c in self._full_deck if id(c) not in ids]
        self._draw_pile = [c for c in self._draw_pile if id(c) not in ids]

    def _finish_blind_win(self, saved_by_bones: bool = False) -> None:
        self._unused_discards += max(0, self._discards_left)
        self._temp_hand_size_bonus = 0
        for j in self._jokers:
            j.hidden = False
        for hc in self._hand:
            hc.hidden = False

        # End-of-round Joker updates, Rental deduction, and Perishable ticks run BEFORE held-in-hand Gold/Blue-Seal Mime retriggers
        slot = self._blind_on_deck
        for j in list(self._jokers):
            if not j.debuff:
                if j.key == "j_invisible":
                    j.ability["invis_rounds"] = int(j.ability.get("invis_rounds", 0)) + 1
                elif j.key == "j_hit_the_road":
                    j.ability["x_mult"] = 1.0
                elif j.key == "j_rocket":
                    if slot == "Boss":
                        ex = j.ability.get("extra")
                        if not isinstance(ex, dict):
                            ex = {
                                "dollars": int(j.ability.get("dollars", 1) or 1),
                                "increase": int(j.ability.get("increase", 2) or 2),
                            }
                            j.ability["extra"] = ex
                        ex["dollars"] = int(ex.get("dollars", 1)) + int(ex.get("increase", 2))
                elif j.key == "j_egg":
                    egg_inc = int(j.ability.get("extra", 3) or 3)
                    j.ability["extra_value"] = int(j.ability.get("extra_value", 0) or 0) + egg_inc
                    j.sell_cost += egg_inc
                elif j.key == "j_ice_cream":
                    pass
                elif j.key == "j_popcorn":
                    nm = int(j.ability.get("mult", 20)) - 4
                    if nm <= 0:
                        self._jokers.remove(j)
                    else:
                        j.ability["mult"] = nm
                elif j.key == "j_turtle_bean":
                    ex_tb = j.ability.get("extra") if isinstance(j.ability.get("extra"), dict) else {}
                    cur_hs = int(j.ability.get("h_size", ex_tb.get("h_size", 5)) or 5)
                    h_mod = int(ex_tb.get("h_mod", 1) or 1)
                    nh = cur_hs - h_mod
                    if nh <= 0:
                        self._jokers.remove(j)
                    else:
                        j.ability["h_size"] = nh
                        j.ability["extra"] = {"h_size": nh, "h_mod": h_mod}
                elif j.key == "j_gros_michel":
                    if self._rng.random() < min(1.0, self._prob_mult() / 6.0):
                        self._jokers.remove(j)
                        self._gros_michel_extinct = True
                elif j.key == "j_cavendish":
                    if self._rng.random() < min(1.0, self._prob_mult() / 1000.0):
                        self._jokers.remove(j)
                elif j.key == "j_gift":
                    gift_inc = int(j.ability.get("extra", 1) or 1)
                    for gj in self._jokers:
                        gj.ability["extra_value"] = int(gj.ability.get("extra_value", 0) or 0) + gift_inc
                        gj.sell_cost += gift_inc
                    for gc in self._consumables:
                        self._cons_extra_value[gc.sort_id] = int(self._cons_extra_value.get(gc.sort_id, 0) or 0) + gift_inc
                        gc.sell_cost += gift_inc
            # Gold Stake Rental / Perishable ticks
            if j.rental:
                self._money -= 3
            if j.perishable and j.perish_tally is not None and j.perish_tally > 0:
                j.perish_tally -= 1
                if j.perish_tally <= 0:
                    j.debuff = True
        self._sync_bankrupt_at()
        self._reindex_areas()

        # Held-in-hand end-of-round effects (Gold card +$3, Blue Seal planet, Mime + Blueprint/Brainstorm retriggers)
        mime_reps = self._count_joker_copies("j_mime")
        last_hand = self._hands_played_this_round[-1] if self._hands_played_this_round else "Pair"
        for hc in self._hand:
            if hc.debuff:
                continue
            reps = 1 + (1 if hc.seal == "Red" else 0) + mime_reps
            if hc.is_gold:
                self._money += 3 * reps
            if hc.seal == "Blue":
                pkey = _PLANET_FOR_HAND.get(last_hand, "c_mercury")
                for _ in range(reps):
                    if len(self._consumables) < self._effective_consumable_slots():
                        self._add_consumable(pkey)

        # Perkeo end-of-round triggered on shop leave in Balatro; handled in next_round()
        # Blind reward calculation
        bdef = BLINDS.get(self._blind.key, {})
        blind_dollars = (
            0
            if (saved_by_bones or (slot == "Small" and self._stake >= 2))
            else int(bdef.get("dollars", 5) or 5)
        )
        hands_dollars = (2 * self._hands_left) if self._deck == "b_green" else self._hands_left
        discards_dollars = self._discards_left if self._deck == "b_green" else 0
        # Econ jokers
        econ_dollars = 0
        for j in self._jokers:
            if j.debuff:
                continue
            if j.key == "j_golden":
                econ_dollars += 4
            elif j.key == "j_cloud_9":
                econ_dollars += sum(1 for c in self._full_deck if not c.hidden and not c.is_stone and c.rank_id == 9)
            elif j.key == "j_rocket":
                ex = j.ability.get("extra")
                if isinstance(ex, dict):
                    econ_dollars += int(ex.get("dollars", 1) or 1)
                else:
                    econ_dollars += int(j.ability.get("dollars", 1) or 1)
            elif j.key == "j_satellite":
                econ_dollars += len(self._planets_used)
            elif j.key == "j_delayed_grat" and self._discards_used == 0:
                econ_dollars += 2 * self._discards_left
        # Interest
        interest = 0
        if self._deck != "b_green" and self._money >= 5:
            cap_tiers = self._interest_cap // 5
            per_tier = self._interest_amount + sum(1 for j in self._jokers if not j.debuff and j.key == "j_to_the_moon")
            interest = min(cap_tiers, max(0, self._money) // 5) * per_tier

        self._round_eval_dollars = blind_dollars + hands_dollars + discards_dollars + econ_dollars + interest

        # Clear round-scoped card/joker flags, return hand+discard to deck (state_events.lua:237,250), disable active blind
        self._blind.disabled = True
        self._crimson_heart_prepped = False
        for j in self._jokers:
            j.debuff = bool(j.perishable and j.perish_tally == 0)
        self._sync_bankrupt_at()
        for c in self._full_deck:
            c.hidden = False
            c.forced_selection = False
            c.highlighted = False
            c.debuff = False
        self._hand = []
        self._draw_pile = list(self._full_deck)
        self._roll_round_targets()

        if slot == "Boss" and self._ante >= 8:
            self._won = True
            self._state_name = "ROUND_EVAL"
            return

        self._state_name = "ROUND_EVAL"

    def cash_out(self) -> GameState:
        self._money += self._round_eval_dollars
        self._round_eval_dollars = 0
        # Apply tag_investment on Boss win
        if self._blind_on_deck == "Boss":
            inv_cnt = self._tags.count("tag_investment")
            if inv_cnt:
                self._money += 25 * inv_cnt
                self._tags = [t for t in self._tags if t != "tag_investment"]

        # Advance blind/ante on cash_out before populating shop so shop sees next blind & new Ante voucher
        slot = self._blind_on_deck
        if slot in self._blind_choices:
            self._blind_choices[slot]["state"] = "Defeated"
        if slot == "Small":
            self._blind_on_deck = "Big"
            self._blind_choices["Big"]["state"] = "Select"
        elif slot == "Big":
            self._blind_on_deck = "Boss"
            self._blind_choices["Boss"]["state"] = "Select"
        elif slot == "Boss":
            self._ante += 1
            self._blind_ante += 1
            for j in self._jokers:
                if not j.debuff and j.key == "j_campfire":
                    j.ability["x_mult"] = 1.0
            self._roll_ante_blinds(self._ante)

        self._targets["most_played_poker_hand"] = self._most_played_hand() or "High Card"

        # Balatro 1.0.1o button_callbacks.lua:2928-2930: reset round counters & ensure hand empty / deck full in SHOP
        self._hand = []
        self._draw_pile = list(self._full_deck)
        base_h, base_d = self._effective_hands_discards()
        self._hands_left = base_h
        self._discards_left = base_d
        self._jokers_purchased = 0

        self._reroll_cost = self._base_reroll_cost
        if "tag_d_six" in self._tags:
            self._tags.remove("tag_d_six")
            self._reroll_cost = 0
        self._free_rerolls = sum(1 for j in self._jokers if not j.debuff and j.key == "j_chaos")
        self._populate_shop(is_reroll=False)
        self._state_name = "SHOP"
        return self.get_state()

    def _apply_hook_discard_effects(self, disc_cards: List[PlayingCard]) -> None:
        if not disc_cards:
            return
        parei = self._has_joker("j_pareidolia")
        mail_id = self._targets.get("mail_rank_id")
        mail_copies = self._count_joker_copies("j_mail")
        if mail_copies > 0 and mail_id:
            hits = sum(1 for c in disc_cards if not c.debuff and c.rank_id == mail_id)
            self._money += 5 * hits * mail_copies
        faceless_copies = self._count_joker_copies("j_faceless")
        if faceless_copies > 0 and sum(1 for c in disc_cards if c.is_face(pareidolia=parei)) >= 3:
            self._money += 5 * faceless_copies
        for j in list(self._jokers):
            if j.debuff:
                continue
            if j.key == "j_green_joker":
                j.ability["mult"] = max(0.0, float(j.ability.get("mult", 0)) - 1.0)
            elif j.key == "j_ramen":
                nx = max(1.0, round(float(j.ability.get("x_mult", 2.0)) - 0.01 * len(disc_cards), 4))
                j.ability["x_mult"] = nx
                if nx <= 1.0:
                    self._jokers.remove(j)
                    self._reindex_areas()
                    self._sync_bankrupt_at()
            elif j.key == "j_yorick":
                rem = int(j.ability.get("yorick_discards", 23)) - len(disc_cards)
                while rem <= 0:
                    j.ability["x_mult"] = round(float(j.ability.get("x_mult", 1.0)) + 1.0, 4)
                    rem += 23
                j.ability["yorick_discards"] = rem
            elif j.key == "j_hit_the_road":
                jacks = sum(1 for c in disc_cards if not c.debuff and c.rank_id == 11)
                if jacks:
                    j.ability["x_mult"] = round(float(j.ability.get("x_mult", 1.0)) + 0.5 * jacks, 4)
            elif j.key == "j_castle":
                csuit = self._targets.get("castle_suit")
                hits = sum(1 for c in disc_cards if not c.debuff and c.is_suit(csuit, smeared=self._has_joker("j_smeared")))
                if hits:
                    ex = j.ability.get("extra") if isinstance(j.ability.get("extra"), dict) else {}
                    ex["chips"] = float(ex.get("chips", 0)) + 3.0 * hits
                    j.ability["extra"] = ex
        for c in disc_cards:
            if not c.debuff and c.seal == "Purple":
                self._add_random_tarot()

    def discard(self, cards: List[int], joker_order: Optional[List[int]] = None) -> GameState:
        with self._use_rng(f"combat:{self._ante}:{self._round}"):
            return self._discard_impl(cards, joker_order)

    def _discard_impl(self, cards: List[int], joker_order: Optional[List[int]] = None) -> GameState:
        if self._discards_left <= 0:
            return self.get_state()
        if joker_order is not None:
            self.reorder_jokers(joker_order)
        idx_set = set(cards)
        disc_cards = [self._hand[i - 1] for i in cards if 1 <= i <= len(self._hand)]
        if not disc_cards:
            return self.get_state()
        self._discards_left -= 1
        self._discards_used += 1

        # Trigger first-discard-only jokers
        if self._discards_used == 1:
            burnt_copies = self._count_joker_copies("j_burnt")
            if burnt_copies > 0:
                d_hname, _, _ = evaluate_poker_hand(
                    disc_cards,
                    four_fingers=self._has_joker("j_four_fingers"),
                    shortcut=self._has_joker("j_shortcut"),
                    smeared=self._has_joker("j_smeared"),
                    splash=self._has_joker("j_splash"),
                )
                self._level_hand(d_hname, burnt_copies)
        if self._discards_used == 1 and len(disc_cards) == 1 and self._has_joker("j_trading"):
            self._destroy_cards(disc_cards)
            self._money += 3
        self._apply_hook_discard_effects(disc_cards)

        self._hand = [c for c in self._hand if c.index not in idx_set]
        bkey = self._blind.key if not self._blind.disabled else ""
        self._draw_to_hand(exact_cards=3 if bkey == "bl_serpent" else None)
        self._state_name = "SELECTING_HAND"
        return self.get_state()

    def _level_hand(self, hname: str, delta: int) -> None:
        if hname not in self._hands:
            return
        h = self._hands[hname]
        lc, lm = _HAND_LEVEL_UP.get(hname, (15, 1))
        new_lv = max(1, h.level + delta)
        diff = new_lv - h.level
        h.level = new_lv
        h.chips = max(5, h.chips + lc * diff)
        h.mult = max(1, h.mult + lm * diff)

    def _apply_consumable_effect(self, key: str, targets: Optional[List[int]] = None) -> None:
        with self._use_rng(f"combat:{self._ante}:{self._round}"):
            self._apply_consumable_effect_impl(key, targets=targets)

    def _apply_consumable_effect_impl(self, key: str, targets: Optional[List[int]] = None) -> None:
        if key in PLANETS:
            self._planets_used.add(key)
            hname = PLANET_HAND_MAP.get(key)
            if hname:
                self._level_hand(hname, 1)
                for j in self._jokers:
                    if not j.debuff and j.key == "j_constellation":
                        j.ability["x_mult"] = round(float(j.ability.get("x_mult", 1.0)) + float(j.ability.get("extra", 0.1) or 0.1), 4)
            self._last_tarot_planet = key
            return

        t_cards = [self._hand[i - 1] for i in (targets or []) if 1 <= i <= len(self._hand)]
        prev_last_tp = self._last_tarot_planet
        if key in TAROTS:
            self._tarots_used += 1
            self._last_tarot_planet = key
            for j in self._jokers:
                if not j.debuff and j.key == "j_fortune_teller":
                    j.ability["mult"] = float(j.ability.get("mult", 0)) + 1.0

        # Tarots
        if key == "c_hermit":
            self._money += min(20, max(0, self._money))
        elif key == "c_temperance":
            self._money += min(50, sum(j.sell_cost for j in self._jokers))
        elif key == "c_fool":
            if prev_last_tp and prev_last_tp != "c_fool" and len(self._consumables) < self._effective_consumable_slots():
                self._add_consumable(prev_last_tp)
        elif key == "c_emperor":
            for _ in range(2):
                self._add_random_tarot()
        elif key == "c_high_priestess":
            v_planets = self._visible_planet_keys()
            for _ in range(2):
                if len(self._consumables) < self._effective_consumable_slots():
                    used_c = self._used_consumable_keys()
                    pool_p = [k for k in v_planets if k not in used_c] or v_planets
                    self._add_consumable(self._rng.choice(pool_p))
        elif key == "c_judgement":
            self._create_random_joker(rarity=None)
        elif key == "c_wheel_of_fortune":
            cands = [j for j in self._jokers if j.edition is None]
            if cands and self._rng.random() < min(1.0, self._prob_mult() / 4.0):
                tgt = self._rng.choice(cands)
                tgt.edition = self._rng.choices(["foil", "holo", "polychrome"], weights=[50, 35, 15], k=1)[0]
                self._recalc_joker_cost_and_sell(tgt)
                self._sync_swashbuckler_mult()
        elif key == "c_magician":
            for c in t_cards:
                c.enhancement = "m_lucky"
        elif key == "c_empress":
            for c in t_cards:
                c.enhancement = "m_mult"
        elif key == "c_heirophant":
            for c in t_cards:
                c.enhancement = "m_bonus"
        elif key == "c_lovers":
            for c in t_cards:
                c.enhancement = "m_wild"
        elif key == "c_chariot":
            for c in t_cards:
                c.enhancement = "m_steel"
        elif key == "c_justice":
            for c in t_cards:
                c.enhancement = "m_glass"
        elif key == "c_devil":
            for c in t_cards:
                c.enhancement = "m_gold"
        elif key == "c_tower":
            for c in t_cards:
                c.enhancement = "m_stone"
        elif key == "c_strength":
            for c in t_cards:
                nr = 2 if c.rank_id == 14 else c.rank_id + 1
                c.rank_id = nr
                c.rank = ID_TO_RANK[nr]
                c.base_chips = RANK_BASE_CHIPS[nr]
        elif key == "c_hanged_man":
            self._hand = [c for c in self._hand if id(c) not in {id(x) for x in t_cards}]
            self._destroy_cards(t_cards)
            self._reindex_areas()
        elif key == "c_death" and len(t_cards) >= 2:
            left, right = t_cards[0], t_cards[1]
            left.rank = right.rank
            left.rank_id = right.rank_id
            left.suit = right.suit
            left.base_chips = right.base_chips
            left.bonus_chips = right.bonus_chips
            left.enhancement = right.enhancement
            left.edition = right.edition
            left.seal = right.seal
        elif key == "c_star":
            for c in t_cards:
                c.suit = "Diamonds"
        elif key == "c_moon":
            for c in t_cards:
                c.suit = "Clubs"
        elif key == "c_sun":
            for c in t_cards:
                c.suit = "Hearts"
        elif key == "c_world":
            for c in t_cards:
                c.suit = "Spades"
        # Spectrals
        elif key == "c_trance":
            for c in t_cards:
                c.seal = "Blue"
        elif key == "c_deja_vu":
            for c in t_cards:
                c.seal = "Red"
        elif key == "c_medium":
            for c in t_cards:
                c.seal = "Purple"
        elif key == "c_talisman":
            for c in t_cards:
                c.seal = "Gold"
        elif key == "c_aura":
            for c in t_cards:
                c.edition = self._rng.choices(["foil", "holo", "polychrome"], weights=[50, 35, 15], k=1)[0]
        elif key == "c_cryptid" and t_cards:
            src = t_cards[0]
            for _ in range(2):
                cp = copy.copy(src)
                cp.sort_id = self._next_id()
                self._full_deck.append(cp)
                self._hand.append(cp)
            self._on_card_added_to_deck(2)
            self._reindex_areas()
        elif key == "c_immolate":
            if not self._hand:
                return
            self._money += 20
            victs = self._rng.sample(self._hand, min(5, len(self._hand)))
            vids = {id(v) for v in victs}
            self._hand = [c for c in self._hand if id(c) not in vids]
            self._destroy_cards(victs)
            self._reindex_areas()
        elif key == "c_familiar" or key == "c_grim" or key == "c_incantation":
            if self._hand:
                v = self._rng.choice(self._hand)
                self._hand.remove(v)
                self._destroy_cards([v])
            cnt = 3 if key == "c_familiar" else (2 if key == "c_grim" else 4)
            r_pool = [11, 12, 13] if key == "c_familiar" else ([14] if key == "c_grim" else list(range(2, 11)))
            for _ in range(cnt):
                nc = self._make_card(
                    self._rng.choice(r_pool),
                    self._rng.choice(SUITS),
                    enhancement=self._rng.choice(_SPECTRAL_CREATE_ENHANCEMENTS),
                )
                self._full_deck.append(nc)
                self._hand.append(nc)
            self._on_card_added_to_deck(cnt)
            self._reindex_areas()
        elif key == "c_wraith":
            self._money = 0
            self._create_random_joker(rarity=3)
        elif key == "c_soul":
            self._create_random_joker(legendary=True)
        elif key == "c_black_hole":
            for hn in self._hands:
                self._level_hand(hn, 1)
        elif key == "c_ectoplasm":
            cands = [j for j in self._jokers if j.edition is None]
            if cands:
                tgt = self._rng.choice(cands)
                tgt.edition = "negative"
                self._recalc_joker_cost_and_sell(tgt)
                self._sync_swashbuckler_mult()
                self._ectoplasm_uses += 1
                self._hand_size = max(1, self._hand_size - self._ectoplasm_uses)
        elif key == "c_hex":
            cands = [j for j in self._jokers if j.edition is None]
            if cands:
                keep = self._rng.choice(cands)
                keep.edition = "polychrome"
                self._recalc_joker_cost_and_sell(keep)
                self._jokers = [j for j in self._jokers if j is keep or j.eternal]
                self._reindex_areas()
                self._sync_bankrupt_at()
        elif key == "c_ankh" and self._jokers:
            keep = self._rng.choice(self._jokers)
            self._jokers = [j for j in self._jokers if j is keep or j.eternal]
            if len(self._jokers) < self._effective_joker_slots():
                cp = copy.deepcopy(keep)
                cp.sort_id = self._next_id()
                if cp.edition == "negative":
                    cp.edition = None
                    self._recalc_joker_cost_and_sell(cp)
                self._jokers.append(cp)
            self._reindex_areas()
            self._sync_bankrupt_at()
        elif key == "c_sigil" and self._hand:
            s = self._rng.choice(SUITS)
            for c in self._hand:
                c.suit = s
        elif key == "c_ouija" and self._hand:
            r = self._rng.randint(2, 14)
            for c in self._hand:
                c.rank_id = r
                c.rank = ID_TO_RANK[r]
                c.base_chips = RANK_BASE_CHIPS[r]
            self._hand_size = max(1, self._hand_size - 1)
        if self._state_name == "SELECTING_HAND":
            self._refresh_card_debuffs()

    def use_consumable(self, index: int, targets: Optional[List[int]] = None) -> GameState:
        if not (1 <= index <= len(self._consumables)):
            return self.get_state()
        cons = self._consumables.pop(index - 1)
        self._cons_extra_value.pop(cons.sort_id, None)
        self._reindex_areas()
        self._apply_consumable_effect(cons.key, targets=targets)
        self._refresh_pack_card_legality()
        return self.get_state()

    def sell_joker(self, index: int) -> GameState:
        with self._use_rng(f"combat:{self._ante}:{self._round}"):
            return self._sell_joker_impl(index)

    def _sell_joker_impl(self, index: int) -> GameState:
        if not (1 <= index <= len(self._jokers)):
            return self.get_state()
        j = self._jokers[index - 1]
        if j.eternal:
            return self.get_state()
        self._jokers.pop(index - 1)
        self._money += j.sell_cost
        self._sync_bankrupt_at()
        self._reindex_areas()

        if j.key == "j_astronomer" and (self._state_name == "SHOP" or self._return_state_after_pack == "SHOP"):
            self._reprice_current_shop()
        if j.key == "j_diet_cola" and not j.debuff:
            self._tags.append("tag_double")
        elif j.key == "j_chaos" and not j.debuff:
            self._free_rerolls = max(0, self._free_rerolls - 1)
        elif j.key == "j_luchador" and not j.debuff and self._blind.boss and not self._blind.disabled:
            self._disable_active_blind()
        elif (
            j.key == "j_invisible"
            and not j.debuff
            and int(j.ability.get("invis_rounds", 0)) >= int(j.ability.get("extra", 2) or 2)
        ):
            if self._jokers and len(self._jokers) < self._effective_joker_slots():
                src = self._rng.choice(self._jokers)
                cp = copy.deepcopy(src)
                cp.sort_id = self._next_id()
                if cp.edition == "negative":
                    cp.edition = None
                    self._recalc_joker_cost_and_sell(cp)
                self._jokers.append(cp)
                self._reindex_areas()

        self._refresh_pack_card_legality()

        if self._blind.key == "bl_final_leaf" and not self._blind.disabled:
            self._blind.disabled = True
            self._apply_blind_debuffs()
        elif self._state_name == "SELECTING_HAND" and j.key in ("j_smeared", "j_pareidolia"):
            self._refresh_card_debuffs()

        for oj in self._jokers:
            if not oj.debuff and oj.key == "j_campfire":
                oj.ability["x_mult"] = round(float(oj.ability.get("x_mult", 1.0)) + 0.25, 4)
        self._sync_bankrupt_at()
        return self.get_state()

    def sell_consumable(self, index: int) -> GameState:
        if not (1 <= index <= len(self._consumables)):
            return self.get_state()
        c = self._consumables.pop(index - 1)
        self._cons_extra_value.pop(c.sort_id, None)
        self._money += c.sell_cost
        self._reindex_areas()
        self._refresh_pack_card_legality()
        for oj in self._jokers:
            if not oj.debuff and oj.key == "j_campfire":
                oj.ability["x_mult"] = round(float(oj.ability.get("x_mult", 1.0)) + 0.25, 4)
        return self.get_state()

    def buy_card(self, area: str, index: int, buy_and_use: bool = False) -> GameState:
        if area in ("jokers", "shop_jokers") and 1 <= index <= len(self._shop_jokers):
            it = self._shop_jokers[index - 1]
            if it.cost > 0 and self._money - it.cost < self._bankrupt_at:
                return self.get_state()
            if it.set == "Joker":
                if len(self._jokers) >= self._effective_joker_slots() and it.edition != "negative":
                    return self.get_state()
                self._shop_jokers.pop(index - 1)
                self._money -= it.cost
                self._add_joker(
                    it.key,
                    edition=it.edition,
                    eternal=it.eternal,
                    perishable=it.perishable,
                    perish_tally=it.perish_tally,
                    rental=it.rental,
                    ability=it.ability,
                    cost=it.cost,
                )
            elif it.set in ("Default", "Enhanced") and it.card is not None:
                self._shop_jokers.pop(index - 1)
                self._money -= it.cost
                cp = copy.copy(it.card)
                cp.sort_id = self._next_id()
                self._full_deck.append(cp)
                if not self._hand:
                    self._draw_pile.append(cp)
                self._on_card_added_to_deck(1)
            else:
                if buy_and_use:
                    if not self._can_use_consumable_key(it.key, it.set, from_shop=True):
                        return self.get_state()
                    self._shop_jokers.pop(index - 1)
                    self._money -= it.cost
                    self._apply_consumable_effect(it.key)
                else:
                    if len(self._consumables) >= self._effective_consumable_slots() and it.edition != "negative":
                        return self.get_state()
                    self._shop_jokers.pop(index - 1)
                    self._money -= it.cost
                    self._add_consumable(it.key, edition=it.edition)
            for idx, sit in enumerate(self._shop_jokers, start=1):
                sit.index = idx

        elif area in ("vouchers", "shop_vouchers") and 1 <= index <= len(self._shop_vouchers):
            v = self._shop_vouchers[index - 1]
            if v.cost > 0 and self._money - v.cost < self._bankrupt_at:
                return self.get_state()
            self._shop_vouchers.pop(index - 1)
            for idx, sv in enumerate(self._shop_vouchers, start=1):
                sv.index = idx
            self._money -= v.cost
            self._apply_voucher(v.key)

        elif area in ("boosters", "shop_boosters") and 1 <= index <= len(self._shop_boosters):
            b = self._shop_boosters[index - 1]
            if b.cost > 0 and self._money - b.cost < self._bankrupt_at:
                return self.get_state()
            self._shop_boosters.pop(index - 1)
            self._money -= b.cost
            for idx, sb in enumerate(self._shop_boosters, start=1):
                sb.index = idx
            self._open_booster(b.key)

        return self.get_state()

    def _reprice_current_shop(self) -> None:
        astro = self._has_joker("j_astronomer")
        for it in self._shop_jokers:
            if it.rental or (it.sort_id in self._coupon_sort_ids):
                continue
            if it.set == "Joker":
                base_c = int(JOKERS.get(it.key, {}).get("cost", 4) or 4)
                ed = it.edition
                base_c += 2 if ed == "foil" else (3 if ed == "holo" else (5 if ed in ("polychrome", "negative") else 0))
                it.cost = self._discounted_cost(base_c)
            elif it.set in ("Tarot", "Planet", "Spectral"):
                tbl = PLANETS if it.set == "Planet" else (SPECTRALS if it.set == "Spectral" else TAROTS)
                base_c = int(tbl.get(it.key, {}).get("cost", 3) or 3)
                it.cost = 0 if (astro and it.set == "Planet") else self._discounted_cost(base_c)
            elif it.set in ("Default", "Enhanced"):
                ed = it.edition
                ed_extra = 2 if ed == "foil" else (3 if ed == "holo" else (5 if ed == "polychrome" else 0))
                it.cost = self._discounted_cost(1 + ed_extra)
        for b in self._shop_boosters:
            if b.sort_id in self._coupon_sort_ids:
                continue
            base_c = int(BOOSTERS.get(b.key, {}).get("cost", 4) or 4)
            b.cost = 0 if (astro and "Celestial" in b.name) else self._discounted_cost(base_c)
        for v in self._shop_vouchers:
            base_c = int(VOUCHERS.get(v.key, {}).get("cost", 10) or 10)
            v.cost = self._discounted_cost(base_c, ignore_coupon=True)

    def _apply_voucher(self, key: str) -> None:
        if key in self._vouchers:
            return
        self._vouchers.append(key)
        if key == "v_clearance_sale":
            self._discount_percent = 25
            self._reprice_current_shop()
            for j in self._jokers:
                self._recalc_joker_cost_and_sell(j)
            for c in self._consumables:
                self._recalc_consumable_cost_and_sell(c)
            self._sync_swashbuckler_mult()
        elif key == "v_liquidation":
            self._discount_percent = 50
            self._reprice_current_shop()
            for j in self._jokers:
                self._recalc_joker_cost_and_sell(j)
            for c in self._consumables:
                self._recalc_consumable_cost_and_sell(c)
            self._sync_swashbuckler_mult()
        elif key in ("v_overstock_norm", "v_overstock_plus"):
            if self._state_name == "SHOP":
                with self._use_rng(f"shop:{self._ante}:{self._round}:overstock:{key}"):
                    self._shop_jokers.append(self._roll_shop_slot(len(self._shop_jokers) + 1))
        elif key == "v_reroll_surplus":
            self._base_reroll_cost = max(1, self._base_reroll_cost - 2)
            self._reroll_cost = max(0, self._reroll_cost - 2)
        elif key == "v_reroll_glut":
            self._base_reroll_cost = max(1, self._base_reroll_cost - 2)
            self._reroll_cost = max(0, self._reroll_cost - 2)
        elif key == "v_crystal_ball":
            self._consumable_slots += 1
        elif key == "v_antimatter":
            self._joker_slots += 1
        elif key == "v_paint_brush":
            self._hand_size += 1
        elif key == "v_palette":
            self._hand_size += 1
        elif key == "v_seed_money":
            self._interest_cap = max(self._interest_cap, 50)
        elif key == "v_money_tree":
            self._interest_cap = max(self._interest_cap, 100)
        elif key in ("v_hieroglyph", "v_petroglyph"):
            self._ante = max(0, self._ante - 1)
            self._blind_ante = max(0, self._blind_ante - 1)
            if key == "v_hieroglyph":
                self._base_hands = max(1, self._base_hands - 1)
            else:
                self._base_discards = max(0, self._base_discards - 1)
            base = self._blind_amount(self._ante)
            for bslot, mult_def in (("Small", 1.0), ("Big", 1.5), ("Boss", None)):
                ch = self._blind_choices.get(bslot)
                if ch and ch.get("state") in ("Select", "Upcoming"):
                    m = float(BLINDS.get(ch.get("key", ""), {}).get("mult", 2.0) or 2.0) if bslot == "Boss" else mult_def
                    ch["chips_needed"] = int(base * m)

    def _make_pack_consumable_entry(self, index: int, key: str, cset: str) -> Dict[str, Any]:
        tbl = PLANETS if cset == "Planet" else (SPECTRALS if cset == "Spectral" else TAROTS)
        cdef = tbl[key]
        mh, xh = _TAROT_HIGHLIGHT.get(key, (0, 0))
        cs = self._can_use_consumable_key(key, cset, from_shop=True)
        return {
            "index": index,
            "sort_id": self._next_id(),
            "key": key,
            "set": cset,
            "name": cdef["name"],
            "min_highlighted": mh,
            "max_highlighted": xh,
            "can_select": cs,
            "can_use": cs,
        }

    def _open_booster(self, bkey: str) -> None:
        pk_id = (self._ante, self._round, bkey)
        pk_seq = self._pack_open_seqs.get(pk_id, 0)
        self._pack_open_seqs[pk_id] = pk_seq + 1
        pk_stream = f"pack:{self._ante}:{self._round}:{bkey}:{pk_seq}"
        with self._use_rng(pk_stream):
            self._open_booster_impl(bkey, pk_stream=pk_stream)

    def _open_booster_impl(self, bkey: str, pk_stream: str = "") -> None:
        bdef = BOOSTERS.get(bkey, {})
        kind = str(bdef.get("kind") or "")
        extra = int(bdef.get("extra", 3) or 3)
        choose = int(bdef.get("choose", 1) or 1)
        self._return_state_after_pack = self._state_name
        self._pack_choices_left = choose
        self._pack_cards = []

        # Hallucination triggers on opening any Booster Pack (1 in 2 per active copy/copier)
        hallu_copies = self._count_joker_copies("j_hallucination")
        if hallu_copies > 0:
            with self._use_rng(f"combat:{self._ante}:{self._round}"):
                for _ in range(hallu_copies):
                    if len(self._consumables) < self._effective_consumable_slots() and self._rng.random() < min(1.0, self._prob_mult() / 2.0):
                        used_c = self._used_consumable_keys()
                        pool_t = [k for k in TAROT_KEYS if k not in used_c] or TAROT_KEYS
                        self._add_consumable(self._rng.choice(pool_t))

        used_held = self._used_consumable_keys()

        if kind == "Buffoon":
            self._pack_type = "BUFFOON_PACK"
            self._state_name = "BUFFOON_PACK"
            for i in range(1, extra + 1):
                sj = self._make_shop_joker(i)
                self._pack_cards.append(
                    {
                        "index": i,
                        "sort_id": sj.sort_id,
                        "key": sj.key,
                        "name": sj.name,
                        "set": "Joker",
                        "rarity": sj.rarity,
                        "cost": sj.cost,
                        "sell_cost": max(1, sj.cost // 2),
                        "edition": sj.edition,
                        "eternal": sj.eternal,
                        "perishable": sj.perishable,
                        "perish_tally": sj.perish_tally,
                        "rental": sj.rental,
                        "ability": sj.ability,
                        "can_select": (sj.edition == "negative") or (len(self._jokers) < self._effective_joker_slots()),
                        "can_use": False,
                    }
                )
        elif kind == "Celestial":
            self._pack_type = "PLANET_PACK"
            self._state_name = "PLANET_PACK"
            used_p: set[str] = set()
            v_planets = self._visible_planet_keys()
            best_hand = self._most_played_hand(visible_only=True)
            tele_planet = _PLANET_FOR_HAND.get(best_hand) if ("v_telescope" in self._vouchers and best_hand) else None
            for i in range(1, extra + 1):
                if i == 1 and tele_planet:
                    used_p.add(tele_planet)
                    self._pack_cards.append(self._make_pack_consumable_entry(i, tele_planet, "Planet"))
                    continue
                if "c_black_hole" not in used_p and "c_black_hole" not in used_held and self._rng.random() < 0.003:
                    used_p.add("c_black_hole")
                    self._pack_cards.append(self._make_pack_consumable_entry(i, "c_black_hole", "Spectral"))
                    continue
                pool = [p for p in v_planets if p not in used_p and p not in used_held] or [
                    p for p in v_planets if p not in used_p
                ] or v_planets
                pkey = self._rng.choice(pool)
                used_p.add(pkey)
                self._pack_cards.append(self._make_pack_consumable_entry(i, pkey, "Planet"))
        elif kind == "Arcana":
            self._pack_type = "TAROT_PACK"
            self._state_name = "TAROT_PACK"
            with self._use_rng(f"{pk_stream}:hand"):
                self._draw_pack_hand()
            used_t: set[str] = set()
            for i in range(1, extra + 1):
                if "v_omen_globe" in self._vouchers and self._rng.random() < 0.20:
                    skey: Optional[str] = None
                    if "c_soul" not in used_t and "c_soul" not in used_held and self._rng.random() < 0.003:
                        skey = "c_soul"
                    if "c_black_hole" not in used_t and "c_black_hole" not in used_held and self._rng.random() < 0.003:
                        skey = "c_black_hole"
                    if skey is None:
                        og_pool = [
                            k for k in SPECTRAL_KEYS
                            if k not in ("c_soul", "c_black_hole") and k not in used_t and k not in used_held
                        ] or [k for k in SPECTRAL_KEYS if k not in ("c_soul", "c_black_hole")]
                        skey = self._rng.choice(og_pool)
                    used_t.add(skey)
                    self._pack_cards.append(self._make_pack_consumable_entry(i, skey, "Spectral"))
                    continue
                if "c_soul" not in used_t and "c_soul" not in used_held and self._rng.random() < 0.003:
                    used_t.add("c_soul")
                    self._pack_cards.append(self._make_pack_consumable_entry(i, "c_soul", "Spectral"))
                    continue
                pool = [t for t in TAROT_KEYS if t not in used_t and t not in used_held] or [
                    t for t in TAROT_KEYS if t not in used_t
                ] or TAROT_KEYS
                tkey = self._rng.choice(pool)
                used_t.add(tkey)
                self._pack_cards.append(self._make_pack_consumable_entry(i, tkey, "Tarot"))
        elif kind == "Spectral":
            self._pack_type = "SPECTRAL_PACK"
            self._state_name = "SPECTRAL_PACK"
            with self._use_rng(f"{pk_stream}:hand"):
                self._draw_pack_hand()
            used_s: set[str] = set()
            for i in range(1, extra + 1):
                skey_sp: Optional[str] = None
                if "c_soul" not in used_s and "c_soul" not in used_held and self._rng.random() < 0.003:
                    skey_sp = "c_soul"
                if "c_black_hole" not in used_s and "c_black_hole" not in used_held and self._rng.random() < 0.003:
                    skey_sp = "c_black_hole"
                if skey_sp is None:
                    pool = [
                        s for s in SPECTRAL_KEYS
                        if s not in used_s and s not in used_held and s not in ("c_soul", "c_black_hole")
                    ] or [s for s in SPECTRAL_KEYS if s not in ("c_soul", "c_black_hole")]
                    skey_sp = self._rng.choice(pool or SPECTRAL_KEYS)
                used_s.add(skey_sp)
                self._pack_cards.append(self._make_pack_consumable_entry(i, skey_sp, "Spectral"))
        elif kind == "Standard":
            self._pack_type = "STANDARD_PACK"
            self._state_name = "STANDARD_PACK"
            for i in range(1, extra + 1):
                pc = self._roll_standard_playing_card(in_pack=True)
                self._pack_cards.append(
                    {
                        "index": i,
                        "sort_id": pc.sort_id,
                        "set": "Default" if pc.enhancement == "none" else "Enhanced",
                        "rank": pc.rank,
                        "rank_id": pc.rank_id,
                        "suit": pc.suit,
                        "base_chips": pc.base_chips,
                        "bonus_chips": pc.bonus_chips,
                        "enhancement": pc.enhancement,
                        "edition": pc.edition,
                        "seal": pc.seal,
                        "can_select": True,
                    }
                )

    def _draw_pack_hand(self) -> None:
        self._draw_pile = list(self._full_deck)
        self._rng.shuffle(self._draw_pile)
        self._hand = []
        self._draw_to_hand()

    def _refresh_pack_card_legality(self) -> None:
        if not self._pack_cards:
            return
        has_j_space = len(self._jokers) < self._effective_joker_slots()
        for pc in self._pack_cards:
            cset = pc.get("set")
            if cset == "Joker":
                pc["can_select"] = (pc.get("edition") == "negative") or has_j_space
                pc["can_use"] = False
            elif cset in ("Tarot", "Planet", "Spectral"):
                cs = self._can_use_consumable_key(str(pc.get("key") or ""), str(cset), from_shop=True)
                pc["can_select"] = cs
                pc["can_use"] = cs
            else:
                pc["can_select"] = True

    def _close_pack(self) -> None:
        self._pack_cards = []
        self._pack_choices_left = 0
        self._pack_type = ""
        self._hand = []
        self._draw_pile = list(self._full_deck)
        self._state_name = self._return_state_after_pack
        if self._state_name == "BLIND_SELECT":
            for i, ptag in enumerate(self._tags):
                if ptag in _PACK_TAG_TO_BOOSTER:
                    self._tags.pop(i)
                    self._open_booster(_PACK_TAG_TO_BOOSTER[ptag])
                    return

    def pack_select(self, index: int, targets: Optional[List[int]] = None) -> GameState:
        if not (1 <= index <= len(self._pack_cards)):
            return self.get_state()
        card = self._pack_cards.pop(index - 1)
        for i, pc in enumerate(self._pack_cards, start=1):
            pc["index"] = i
        cset = card.get("set")
        if cset == "Joker":
            self._add_joker(
                card["key"],
                edition=card.get("edition"),
                eternal=bool(card.get("eternal", False)),
                perishable=bool(card.get("perishable", False)),
                perish_tally=card.get("perish_tally"),
                rental=bool(card.get("rental", False)),
                ability=card.get("ability"),
                cost=card.get("cost"),
            )
        elif cset in ("Default", "Enhanced"):
            nc = self._make_card(
                int(card["rank_id"]),
                str(card["suit"]),
                enhancement=str(card.get("enhancement") or "none"),
                edition=card.get("edition"),
                seal=card.get("seal"),
            )
            self._full_deck.append(nc)
            if not self._hand:
                self._draw_pile.append(nc)
            self._on_card_added_to_deck(1)
        else:
            self._apply_consumable_effect(card["key"], targets=targets)

        self._pack_choices_left -= 1
        if self._pack_choices_left <= 0 or not self._pack_cards:
            self._close_pack()
        else:
            self._refresh_pack_card_legality()
        return self.get_state()

    def pack_skip(self) -> GameState:
        for j in self._jokers:
            if not j.debuff and j.key == "j_red_card":
                j.ability["mult"] = float(j.ability.get("mult", 0)) + 3.0
        self._close_pack()
        return self.get_state()

    def reroll_shop(self) -> GameState:
        cost = 0 if self._free_rerolls > 0 else self._reroll_cost
        if cost > 0 and self._money - cost < self._bankrupt_at:
            return self.get_state()
        self._money -= cost
        if self._free_rerolls > 0:
            self._free_rerolls -= 1
        else:
            self._reroll_cost += 1
        for j in self._jokers:
            if not j.debuff and j.key == "j_flash":
                j.ability["mult"] = float(j.ability.get("mult", 0)) + 2.0
        self._populate_shop(is_reroll=True)
        self._state_name = "SHOP"
        return self.get_state()

    def next_round(self) -> GameState:
        # Perkeo (+ Blueprint/Brainstorm copies) duplicates one held consumable per trigger as Negative
        perkeo_copies = self._count_joker_copies("j_perkeo")
        if perkeo_copies > 0 and self._consumables:
            orig_cons = list(self._consumables)
            with self._use_rng(f"combat:{self._ante}:{self._round}"):
                for _ in range(perkeo_copies):
                    src = self._rng.choice(orig_cons)
                    self._add_consumable(src.key, edition="negative")

        self._shop_jokers = []
        self._shop_vouchers = []
        self._shop_boosters = []
        self._reroll_cost = self._base_reroll_cost
        self._free_rerolls = 0
        self._state_name = "BLIND_SELECT"
        return self.get_state()

    def get_state(self, _reveal_hidden: bool = False) -> GameState:
        self._sync_swashbuckler_mult()
        for c in self._consumables:
            c.can_use = self._can_use_consumable_key(c.key, c.set, from_shop=False)
        for sit in self._shop_jokers:
            if sit.set in ("Tarot", "Planet", "Spectral"):
                sit.can_buy_and_use = self._can_use_consumable_key(sit.key, sit.set, from_shop=True)
        base_h, base_d = self._effective_hands_discards()
        if _reveal_hidden:
            out_hand = list(self._hand)
            out_jokers = list(self._jokers)
        else:
            out_hand = [
                PlayingCard(
                    index=c.index,
                    sort_id=c.sort_id,
                    hidden=True,
                    rank=None,
                    rank_id=0,
                    suit=None,
                    base_chips=0,
                    bonus_chips=0,
                    enhancement="none",
                    edition=None,
                    seal=None,
                    debuff=c.debuff,
                    highlighted=c.highlighted,
                    forced_selection=c.forced_selection,
                    played_this_ante=c.played_this_ante,
                )
                if c.hidden
                else c
                for c in self._hand
            ]
            out_jokers = [
                JokerCard(
                    index=j.index,
                    sort_id=j.sort_id,
                    key="",
                    name="",
                    rarity=0,
                    cost=0,
                    sell_cost=j.sell_cost,
                    edition=j.edition,
                    eternal=j.eternal,
                    perishable=j.perishable,
                    perish_tally=j.perish_tally,
                    rental=j.rental,
                    debuff=j.debuff,
                    hidden=True,
                    can_sell=j.can_sell,
                    ability={},
                )
                if j.hidden
                else j
                for j in self._jokers
            ]
        return GameState(
            raw={
                "unused_discards": self._unused_discards,
                "gros_michel_extinct": bool(self._gros_michel_extinct),
            },
            state=0,
            state_name=self._state_name,
            stage=2,
            ready=True,
            profile=3,
            profile_name="HEADLESS",
            profile_streak=0,
            profile_best_streak=0,
            won=self._won,
            game_over=self._game_over,
            seeded=(self._base_seed is not None),
            deck=self._deck,
            stake=self._stake,
            ante=self._ante,
            round=self._round,
            money=self._money,
            bankrupt_at=self._bankrupt_at,
            interest_cap=self._interest_cap,
            interest_amount=self._interest_amount + sum(1 for j in self._jokers if not j.debuff and j.key == "j_to_the_moon"),
            skips=self._skips,
            probabilities_normal=self._prob_mult(),
            tarots_used=self._tarots_used,
            ecto_minus=self._ectoplasm_uses + 1,
            starting_deck_size=self._starting_deck_size,
            chips=self._chips,
            round_eval_dollars=self._round_eval_dollars,
            hands_left=self._hands_left,
            discards_left=self._discards_left,
            base_hands=base_h,
            base_discards=base_d,
            hands_played=self._hands_played,
            discards_used=self._discards_used,
            jokers_purchased=self._jokers_purchased,
            hand_size=self._effective_hand_size(),
            joker_slots=self._effective_joker_slots(),
            consumable_slots=self._effective_consumable_slots(),
            blind_on_deck=self._blind_on_deck,
            boss_rerolled=self._boss_rerolled,
            blind=copy.copy(self._blind),
            blind_choices=copy.deepcopy(self._blind_choices),
            hand=out_hand,
            jokers=out_jokers,
            consumables=list(self._consumables),
            hands={k: copy.copy(v) for k, v in self._hands.items()},
            hands_played_this_round=list(self._hands_played_this_round),
            vouchers=list(self._vouchers),
            tags=list(self._tags),
            targets=dict(self._targets),
            shop_jokers=list(self._shop_jokers),
            shop_vouchers=list(self._shop_vouchers),
            shop_boosters=list(self._shop_boosters),
            reroll_cost=self._reroll_cost,
            free_rerolls=self._free_rerolls,
            pack_cards=list(self._pack_cards),
            pack_choices_left=self._pack_choices_left,
            pack_type=self._pack_type,
            remaining_deck=sorted(self._draw_pile, key=lambda c: (c.suit or "", c.rank_id, c.sort_id)),
            full_deck=list(self._full_deck),
            total_hands_played=self._total_hands_played,
            last_tarot_planet=self._last_tarot_planet,
        )


def _should_sell_luchador(state: GameState) -> bool:
    return _find_luchador_sell_index(state) is not None


def _handle_verdant_leaf(client: HeadlessBalatroClient, state: GameState) -> Optional[GameState]:
    idx = choose_verdant_leaf_sell(state)
    return client.sell_joker(idx) if idx is not None else None


def _maybe_reorder_utility(client: HeadlessBalatroClient, state: GameState, target_keys: List[str]) -> None:
    if len(state.jokers) < 2:
        return
    identity = list(range(1, len(state.jokers) + 1))
    order: Optional[List[int]] = None
    if state.has_joker("j_blueprint") or state.has_joker("j_brainstorm"):
        if "j_dna" in target_keys and state.hands_played == 0 and state.has_joker("j_dna"):
            order = utility_joker_order(state, "j_dna")
        if order is None:
            for tk in target_keys:
                if state.has_joker(tk):
                    cand = utility_joker_order(state, tk)
                    if cand is not None:
                        order = cand
                        break
    if state.has_joker("j_ceremonial") and not any(j.hidden for j in state.jokers):
        base = order if order is not None else identity
        non_dag = [idx for idx in base if state.jokers[idx - 1].key != "j_ceremonial"]
        dag = [idx for idx in base if state.jokers[idx - 1].key == "j_ceremonial"]
        order = non_dag + dag
    if order is not None and order != identity:
        client.reorder_jokers(order)


def _make_v2_dagger_eval_fn(
    state: GameState,
    v2_ctx: Any,
    v2_search_mod: Any,
) -> Callable[[Sequence[GameState]], List[float]]:
    def _eval(states: Sequence[GameState]) -> List[float]:
        if not states:
            return []
        n_eff_fn = getattr(v2_search_mod, "_n_eff_for_base", None)
        n_eff = int(n_eff_fn(state, v2_ctx)) if n_eff_fn is not None else int(getattr(v2_ctx, "n_sim_samples", 16))
        return list(v2_search_mod._eval_j_full_batch(states, v2_ctx, n_eff)[0])

    return _eval


def run_headless_game(
    deck: str = "b_yellow",
    stake: int = 8,
    seed: Optional[str] = None,
    shop_policy: Optional[Any] = None,
    solver: str = "v1",
    value_model: Optional[Any] = None,
    on_blind_entry: Optional[Callable[[GameState], None]] = None,
    keyed_rng: bool = False,
    solver_ctx: Optional[Any] = None,
) -> Tuple[Dict[str, Any], List[Any]]:
    """Execute one complete headless game in the simulator."""
    if solver not in ("v1", "v2", "v3", "v4"):
        raise ValueError(f"Unsupported solver {solver!r}; expected 'v1', 'v2', 'v3', or 'v4'")
    use_search = solver in ("v2", "v3", "v4")
    v2_ctx: Optional[Any] = None
    v2_search_mod: Any = None
    v4_shadow_fns: Optional[Tuple[Callable[..., Any], Callable[..., Dict[str, float]]]] = None
    if solver == "v2":
        import balatro_ai.solver_v2.search as v2_search_mod
        from balatro_ai.solver_v2.value_model import BootstrapValueV0

        if solver_ctx is not None:
            v2_ctx = solver_ctx
        elif isinstance(value_model, v2_search_mod.V2SolverContext):
            v2_ctx = value_model
        else:
            fast = os.environ.get("BALATRO_AI_FAST_SIM") == "1"
            vm = value_model if value_model is not None else BootstrapValueV0()
            v2_ctx = v2_search_mod.V2SolverContext(
                model=vm,
                n_sim_samples=10 if fast else 16,
                booster_draws=12 if fast else 16,
                reroll_draws=12 if fast else 20,
            )
    elif solver == "v3":
        import balatro_ai.solver_v3.mcts_search as v2_search_mod
        from balatro_ai.solver_v2.value_model import BootstrapValueV0

        if solver_ctx is not None:
            v2_ctx = solver_ctx
        elif isinstance(value_model, v2_search_mod.V3SolverContext):
            v2_ctx = value_model
        else:
            vm = value_model
            if isinstance(vm, (str, os.PathLike)):
                from balatro_ai.solver_v3.policy_value_net import load_policy_value_model

                vm, _ = load_policy_value_model(vm, device="cpu")
            elif vm is None:
                vm = BootstrapValueV0()
            v2_ctx = v2_search_mod.V3SolverContext(model=vm)
    elif solver == "v4":
        import balatro_ai.solver_v4.search_v4 as v2_search_mod
        from balatro_ai.solver_v2.value_model import BootstrapValueV0
        from balatro_ai.solver_v4.bellman_combat import (
            compute_blind_shadow_prices,
            shadow_weights_for_hand_solver,
        )

        v4_shadow_fns = (compute_blind_shadow_prices, shadow_weights_for_hand_solver)
        if solver_ctx is not None:
            v2_ctx = solver_ctx
        elif isinstance(value_model, v2_search_mod.V4SolverContext):
            v2_ctx = value_model
        else:
            fast = os.environ.get("BALATRO_AI_FAST_SIM") == "1"
            vm = value_model
            if isinstance(vm, str) and ("," in vm or "@" in vm):
                from balatro_ai.solver_v4.gpu_server_v4 import CPULiveV4Ensemble

                vm = CPULiveV4Ensemble.from_spec(vm, device="cpu")
            elif isinstance(vm, (str, os.PathLike)):
                from balatro_ai.solver_v4.net_v4 import load_v4_model

                vm, _ = load_v4_model(vm, device="cpu")
            elif vm is None:
                vm = BootstrapValueV0()
            v2_ctx = v2_search_mod.V4SolverContext(
                model=vm,
                n_sim_samples=10 if fast else 16,
                booster_draws=12 if fast else 16,
                reroll_draws=12 if fast else 20,
            )

    client = HeadlessBalatroClient(seed=seed, keyed_rng=True) if keyed_rng else HeadlessBalatroClient(seed=seed)
    st = client.start_run(deck=deck, stake=stake, seed=seed)
    last_good = st
    shop_steps = 0
    policy_shop_actions = 0
    blind_steps = 0
    pack_steps = 0
    step_guard = 0
    peak_money = st.money
    a2_cash: Optional[int] = None
    a3_cash: Optional[int] = None
    reroll_over_pack = False
    shop_ms: List[float] = []
    pending_swap_buy: Optional[Tuple[int, str, bool]] = None
    shop_bought_keys: set[str] = set()
    known_jokers_cache: List[Any] = []
    acorn_assignments_cache: List[Any] = []
    shop_trajectories: List[Any] = []

    def _diag_fields(end_st: GameState) -> Dict[str, Any]:
        return {
            "a2_cash": a2_cash,
            "a3_cash": a3_cash,
            "xmult_cnt": sum(1 for j in end_st.jokers if j.key in ROLE_XMULT_KEYS),
            "blue_seals": sum(1 for c in end_st.full_deck if c.seal == "Blue"),
            "steel": sum(1 for c in end_st.full_deck if c.enhancement == "m_steel"),
            "glass": sum(1 for c in end_st.full_deck if c.enhancement == "m_glass"),
            "reroll_over_pack": reroll_over_pack,
            "shop_ms": shop_ms,
        }

    while step_guard < 1500:
        step_guard += 1
        peak_money = max(peak_money, st.money)
        if a2_cash is None and st.ante >= 3:
            a2_cash = int(st.money)
        if a3_cash is None and st.ante >= 4:
            a3_cash = int(st.money)
        if st.jokers and not any(j.hidden for j in st.jokers):
            known_jokers_cache = [copy.copy(j) for j in st.jokers]
            acorn_assignments_cache = []
        elif st.jokers and any(j.hidden for j in st.jokers) and known_jokers_cache:
            st.known_jokers = known_jokers_cache
            if not acorn_assignments_cache or len(acorn_assignments_cache[0]) != len(st.jokers):
                acorn_assignments_cache = init_acorn_assignments(st.jokers, known_jokers_cache)
            st.acorn_assignments = acorn_assignments_cache
        if st.game_over or st.state_name == "GAME_OVER":
            rec = {
                "won": False,
                "deck": deck,
                "stake": stake,
                "ante": last_good.ante,
                "round": last_good.round,
                "death_blind": last_good.blind.name,
                "money": last_good.money,
                "peak_money": peak_money,
            }
            rec.update(_diag_fields(st))
            return rec, shop_trajectories
        if st.won:
            rec = {
                "won": True,
                "deck": deck,
                "stake": stake,
                "ante": st.ante,
                "round": st.round,
                "money": st.money,
                "peak_money": peak_money,
            }
            rec.update(_diag_fields(st))
            return rec, shop_trajectories

        last_good = st
        if st.state_name != "BLIND_SELECT":
            blind_steps = 0
        if "PACK" not in st.state_name and "BOOSTER" not in st.state_name:
            pack_steps = 0
        if st.state_name != "SHOP":
            pending_swap_buy = None
            if "PACK" not in st.state_name and "BOOSTER" not in st.state_name:
                shop_bought_keys.clear()
        if st.state_name == "BLIND_SELECT":
            shop_steps = 0
            policy_shop_actions = 0
            blind_steps += 1
            bdec = (
                None
                if blind_steps > 24
                else (v2_search_mod.solve_blind_select(st, v2_ctx) if use_search else solve_blind_select(st))
            )
            bact = bdec.action if bdec is not None else "select_blind"
            if bact == "reroll_boss":
                st = client.reroll_boss()
            elif bact == "sell_joker":
                st = client.sell_joker(bdec.index)
            elif bact in ("use", "use_consumable"):
                st = client.use_consumable(bdec.index, getattr(bdec, "targets", None) or None)
            elif bact in ("sell", "sell_consumable"):
                st = client.sell_consumable(bdec.index)
            elif bact == "skip_blind":
                blind_steps = 0
                if st.has_joker("j_hallucination") and (st.has_joker("j_blueprint") or st.has_joker("j_brainstorm")):
                    _maybe_reorder_utility(client, st, ["j_hallucination"])
                st = client.skip_blind()
            else:
                blind_steps = 0
                choose_bs_order = getattr(joker_order_mod, "choose_blind_select_joker_order", None)
                if choose_bs_order is not None:
                    dag_fn = _make_v2_dagger_eval_fn(st, v2_ctx, v2_search_mod) if (use_search and v2_ctx is not None) else None
                    bs_ord = choose_bs_order(st, dagger_eval_fn=dag_fn)
                    if bs_ord is not None and bs_ord != list(range(1, len(st.jokers) + 1)):
                        client.reorder_jokers(bs_ord)
                else:
                    bs_util_targets = ["j_burglar"]
                    if len(st.consumables) < st.consumable_slots:
                        bs_util_targets.append("j_cartomancer")
                    if len(st.jokers) < st.joker_slots:
                        bs_util_targets.append("j_riff_raff")
                    if not (st.has_joker("j_blackboard") and not st.has_joker("j_hologram")):
                        bs_util_targets.append("j_certificate")
                    if st.has_joker("j_hologram") or st.has_joker("j_vampire") or st.has_joker("j_stone"):
                        bs_util_targets.append("j_marble")
                    _maybe_reorder_utility(client, st, bs_util_targets)
                if on_blind_entry is not None and bact == "select_blind":
                    on_blind_entry(st)
                st = client.select_blind()
        elif st.state_name == "SELECTING_HAND":
            v2_luch = getattr(v2_search_mod, "choose_luchador_sell", None) if use_search else None
            luch_idx = v2_luch(st, v2_ctx) if v2_luch is not None else _find_luchador_sell_index(st)
            if luch_idx is not None:
                st = client.sell_joker(luch_idx)
                if known_jokers_cache:
                    for ki, kj in enumerate(known_jokers_cache):
                        if kj.key == "j_luchador" and not kj.eternal:
                            known_jokers_cache.pop(ki)
                            break
                acorn_assignments_cache = []
                continue
            par_idx = _find_plant_pareidolia_sell_index(st)
            if par_idx is not None:
                st = client.sell_joker(par_idx)
                if known_jokers_cache:
                    for ki, kj in enumerate(known_jokers_cache):
                        if kj.key == "j_pareidolia" and not kj.eternal:
                            known_jokers_cache.pop(ki)
                            break
                acorn_assignments_cache = []
                continue
            if use_search:
                vl_idx = v2_search_mod.choose_verdant_leaf_sell(st, v2_ctx)
                vl = client.sell_joker(vl_idx) if vl_idx is not None else None
            else:
                vl = _handle_verdant_leaf(client, st)
            if vl is not None:
                st = vl
                continue
            cons = v2_search_mod.decide_in_round_consumable(st, v2_ctx) if use_search else decide_in_round_consumable(st)
            if cons is not None and cons.action in ("use", "use_consumable"):
                st = client.use_consumable(cons.index, cons.targets or None)
                continue
            elif cons is not None and cons.action in ("sell", "sell_consumable"):
                st = client.sell_consumable(cons.index)
                continue
            if (
                getattr(joker_order_mod, "choose_discard_joker_order", None) is None
                and st.discards_used == 0
                and st.discards_left > 0
                and st.has_joker("j_burnt")
            ):
                _maybe_reorder_utility(client, st, ["j_burnt"])
                st = client.get_state()
                if known_jokers_cache:
                    st.known_jokers = known_jokers_cache
                if acorn_assignments_cache:
                    st.acorn_assignments = acorn_assignments_cache
            if st.jokers and any(j.hidden for j in st.jokers):
                acorn_ord = choose_acorn_slot_order(st, acorn_assignments_cache)
                if acorn_ord is not None and acorn_ord != list(range(1, len(st.jokers) + 1)):
                    client.reorder_jokers(acorn_ord)
                    acorn_assignments_cache = permute_acorn_assignments(acorn_assignments_cache, acorn_ord)
                    st = client.get_state()
                    if known_jokers_cache:
                        st.known_jokers = known_jokers_cache
                    st.acorn_assignments = acorn_assignments_cache
            if v4_shadow_fns is not None and v2_ctx is not None:
                sw_v4 = v4_shadow_fns[1](v4_shadow_fns[0](st, v2_ctx))
                dec = solve_hand(st, shadow_weights=sw_v4)
            else:
                dec = solve_hand(st)
            if dec.action == "discard":
                st_before_disc = st
                disc_cards = [st.hand[i - 1] for i in dec.card_indices if 1 <= i <= len(st.hand)]
                if acorn_assignments_cache and dec.joker_order:
                    acorn_assignments_cache = permute_acorn_assignments(acorn_assignments_cache, dec.joker_order)
                st = client.discard(dec.card_indices, dec.joker_order)
                if acorn_assignments_cache and any(j.hidden for j in st_before_disc.jokers):
                    acorn_assignments_cache = update_acorn_assignments_after_discard(
                        st, acorn_assignments_cache, disc_cards
                    )
            else:
                st_before_play = st
                st = client.play(dec.card_indices, dec.joker_order)
                if acorn_assignments_cache and any(j.hidden for j in st_before_play.jokers):
                    acorn_assignments_cache = filter_acorn_assignments_after_play(
                        st_before_play, dec.card_indices, dec.joker_order, st, acorn_assignments_cache
                    )
        elif st.state_name == "ROUND_EVAL":
            st = client.cash_out()
        elif st.state_name == "SHOP":
            shop_steps += 1
            if isinstance(st.raw, dict) and shop_bought_keys:
                st.raw["_shop_bought_keys"] = sorted(shop_bought_keys)
            if pending_swap_buy is not None:
                want_sid, want_key, want_use = pending_swap_buy
                pending_swap_buy = None
                target_it = next(
                    (
                        it for it in st.shop_jokers
                        if ((want_sid and it.sort_id == want_sid) or (not want_sid and it.key == want_key))
                    ),
                    None,
                )
                if target_it is None and want_key:
                    target_it = next((it for it in st.shop_jokers if it.key == want_key), None)
                if target_it is not None and (target_it.cost <= 0 or target_it.cost <= st.money - st.bankrupt_at):
                    target_idx = target_it.index or next(
                        (pos for pos, it in enumerate(st.shop_jokers, 1) if it is target_it), 1
                    )
                    if target_it.set == "Joker":
                        if len(st.jokers) < st.joker_slots or target_it.edition == "negative":
                            if not target_it.rental and target_it.key != "j_diet_cola":
                                shop_bought_keys.add(target_it.key)
                            st = client.buy_card("jokers", target_idx, buy_and_use=False)
                            continue
                    elif want_use or target_it.set in ("Tarot", "Planet", "Spectral"):
                        st = client.buy_card("jokers", target_idx, buy_and_use=True)
                        continue
            max_pol_actions = 34 if st.ante == 8 else 24
            max_shop_steps = 56 if st.ante == 8 else 40
            if policy_shop_actions >= max_pol_actions or shop_steps > max_shop_steps:
                _maybe_reorder_utility(client, st, ["j_perkeo"])
                st = client.next_round()
                continue
            if (not use_search) or (not getattr(v2_search_mod, "_SHOP_CONS_MERGED", False)):
                cdec = v2_search_mod.decide_shop_consumable(st, v2_ctx) if use_search else decide_shop_consumable(st)
                if cdec is not None:
                    if cdec.action == "sell_joker":
                        st = client.sell_joker(cdec.index)
                    elif cdec.action in ("sell", "sell_consumable"):
                        st = client.sell_consumable(cdec.index)
                    else:
                        st = client.use_consumable(cdec.index)
                    continue

            t_shop0 = time.perf_counter()
            if shop_policy is not None:
                from balatro_ai.train.shop_transformer import choose_shop_action

                sdec, _, _, _, _ = choose_shop_action(
                    st,
                    model=shop_policy,
                    deterministic=True,
                    shop_actions_taken=policy_shop_actions,
                )
                if sdec.action == "next_round":
                    ov = choose_ante8_boss_shop_override(st, shop_actions_taken=policy_shop_actions)
                    if ov is not None:
                        sdec = ov
            elif use_search:
                sdec = v2_search_mod.solve_shop(st, v2_ctx, shop_actions_taken=policy_shop_actions)
            else:
                sdec = solve_shop(st, shop_actions_taken=policy_shop_actions)
            if sdec.action not in ("use_consumable", "sell_consumable"):
                policy_shop_actions += 1
            shop_ms.append((time.perf_counter() - t_shop0) * 1000.0)

            if sdec.action == "buy_joker":
                bought_it = next((it for it in st.shop_jokers if it.index == sdec.index), None)
                if (
                    bought_it is not None
                    and bought_it.set == "Joker"
                    and not bought_it.rental
                    and bought_it.key != "j_diet_cola"
                    and "Campfire" not in (sdec.reason or "")
                ):
                    shop_bought_keys.add(bought_it.key)
                st = client.buy_card(sdec.area, sdec.index, buy_and_use=False)
            elif sdec.action == "buy_and_use":
                st = client.buy_card(sdec.area, sdec.index, buy_and_use=True)
            elif sdec.action == "use_consumable":
                st = client.use_consumable(sdec.index)
            elif sdec.action == "sell_consumable":
                st = client.sell_consumable(sdec.index)
            elif sdec.action == "buy_voucher":
                st = client.buy_card(sdec.area, sdec.index)
            elif sdec.action == "buy_booster":
                if st.has_joker("j_hallucination") and (st.has_joker("j_blueprint") or st.has_joker("j_brainstorm")):
                    _maybe_reorder_utility(client, st, ["j_hallucination"])
                st = client.buy_card(sdec.area, sdec.index)
            elif sdec.action == "sell_joker":
                if sdec.buy_after_sell_sort_id or sdec.buy_after_sell_key:
                    pending_swap_buy = (
                        int(sdec.buy_after_sell_sort_id or 0),
                        str(sdec.buy_after_sell_key or ""),
                        bool(getattr(sdec, "buy_after_sell_use", False)),
                    )
                st = client.sell_joker(sdec.index)
            elif sdec.action == "reroll":
                paid_cost = 0 if st.free_rerolls > 0 else st.reroll_cost
                if (
                    paid_cost > 0
                    and st.money - paid_cost >= st.bankrupt_at
                    and any(b.cost == 0 or (st.money - b.cost >= st.bankrupt_at) for b in st.shop_boosters)
                ):
                    reroll_over_pack = True
                st = client.reroll_shop()
            else:
                _maybe_reorder_utility(client, st, ["j_perkeo"])
                st = client.next_round()
        elif "PACK" in st.state_name or "BOOSTER" in st.state_name:
            pack_steps += 1
            if pack_steps > 24:
                pack_steps = 0
                st = client.pack_skip()
                continue
            pdec = v2_search_mod.solve_pack(st, v2_ctx) if use_search else solve_pack(st)
            if pdec.action == "sell_joker":
                st = client.sell_joker(pdec.index)
            elif pdec.action in ("sell", "sell_consumable"):
                st = client.sell_consumable(pdec.index)
            elif pdec.action in ("use", "use_consumable"):
                st = client.use_consumable(pdec.index, pdec.targets or None)
            elif pdec.action == "pack_select":
                pack_steps = 0
                st = client.pack_select(pdec.index, pdec.targets)
            else:
                pack_steps = 0
                st = client.pack_skip()
        else:
            break

    rec = {
        "won": False,
        "deck": deck,
        "stake": stake,
        "ante": last_good.ante,
        "round": last_good.round,
        "death_blind": "StepLimit",
        "money": last_good.money,
        "peak_money": peak_money,
    }
    rec.update(_diag_fields(st))
    return rec, shop_trajectories


def _bench_worker(args: Tuple[str, int, str]) -> Dict[str, Any]:
    import os
    os.environ.setdefault("BALATRO_AI_FAST_SIM", "1")
    deck, stake, seed = args
    rec, _ = run_headless_game(deck=deck, stake=stake, seed=seed)
    return rec


def benchmark_parallel(
    decks: List[str],
    runs: int = 60,
    stake: int = 8,
    seed_prefix: str = "CAL",
    workers: int = 0,
) -> Dict[str, Dict[str, Any]]:
    import os
    from concurrent.futures import ProcessPoolExecutor

    n_workers = workers if workers > 0 else max(1, min(os.cpu_count() or 4, 24))
    tasks: List[Tuple[str, int, str]] = []
    for d in decks:
        for i in range(runs):
            tasks.append((d, stake, f"{seed_prefix}_{d}_{i:04d}"))

    t0 = time.time()
    if n_workers == 1:
        recs = [_bench_worker(t) for t in tasks]
    else:
        with ProcessPoolExecutor(max_workers=n_workers) as ex:
            recs = list(ex.map(_bench_worker, tasks, chunksize=max(1, len(tasks) // (n_workers * 2))))
    dt = max(1e-6, time.time() - t0)

    out: Dict[str, Dict[str, Any]] = {}
    for d in decks:
        sub = [r for r in recs if r["deck"] == d]
        wins = sum(1 for r in sub if r["won"])
        avg_a = sum(r["ante"] for r in sub) / max(1, len(sub))
        a5p = sum(1 for r in sub if r["ante"] >= 5)
        avg_pk = sum(r.get("peak_money", 0) for r in sub) / max(1, len(sub))
        hist: Dict[int, int] = {}
        for r in sub:
            hist[int(r["ante"])] = hist.get(int(r["ante"]), 0) + 1
        out[d] = {
            "wins": wins,
            "runs": len(sub),
            "win_rate": wins / max(1, len(sub)),
            "avg_ante": avg_a,
            "ante5_plus": a5p,
            "avg_peak_money": avg_pk,
            "ante_hist": dict(sorted(hist.items())),
        }
    out["_meta"] = {"elapsed_s": dt, "total_games": len(tasks), "games_per_sec": len(tasks) / dt, "workers": n_workers}
    return out


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Headless Balatro Simulator Benchmark")
    parser.add_argument("--decks", type=str, default="b_yellow,b_blue")
    parser.add_argument("--runs", type=int, default=60)
    parser.add_argument("--stake", type=int, default=8)
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument("--seed-prefix", type=str, default="CAL")
    args = parser.parse_args()
    deck_list = [d.strip() for d in args.decks.split(",") if d.strip()]
    res = benchmark_parallel(deck_list, runs=args.runs, stake=args.stake, seed_prefix=args.seed_prefix, workers=args.workers)
    meta = res.pop("_meta")
    for d, s in res.items():
        print(
            f"{d}: {s['wins']}/{s['runs']} wins ({100.0 * s['win_rate']:.1f}%), "
            f"avg_ante={s['avg_ante']:.2f}, ante5+={s['ante5_plus']}/{s['runs']}, avg_peak=${s['avg_peak_money']:.1f}, hist={s['ante_hist']}"
        )
    print(f"Total {meta['total_games']} games in {meta['elapsed_s']:.2f}s ({meta['games_per_sec']:.1f} games/s, workers={meta['workers']})")

