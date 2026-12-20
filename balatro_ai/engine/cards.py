"""Data models for Balatro 1.0.1o cards, jokers, blinds, consumables, and game state."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional


RANK_TO_ID: Dict[str, int] = {
    "2": 2,
    "3": 3,
    "4": 4,
    "5": 5,
    "6": 6,
    "7": 7,
    "8": 8,
    "9": 9,
    "10": 10,
    "Jack": 11,
    "Queen": 12,
    "King": 13,
    "Ace": 14,
}

ID_TO_RANK: Dict[int, str] = {v: k for k, v in RANK_TO_ID.items()}

RANK_BASE_CHIPS: Dict[int, int] = {
    2: 2,
    3: 3,
    4: 4,
    5: 5,
    6: 6,
    7: 7,
    8: 8,
    9: 9,
    10: 10,
    11: 10,
    12: 10,
    13: 10,
    14: 11,
}

SUITS = ("Spades", "Hearts", "Clubs", "Diamonds")

WHITE_STAKE_BASE_BLINDS = {
    1: 300,
    2: 800,
    3: 2000,
    4: 5000,
    5: 11000,
    6: 20000,
    7: 35000,
    8: 50000,
}

GREEN_STAKE_BASE_BLINDS = {
    1: 300,
    2: 900,
    3: 2600,
    4: 8000,
    5: 20000,
    6: 36000,
    7: 60000,
    8: 100000,
}

GOLD_STAKE_BASE_BLINDS = {
    1: 300,
    2: 1000,
    3: 3200,
    4: 9000,
    5: 25000,
    6: 60000,
    7: 110000,
    8: 200000,
}


def base_blind_amount(ante: int, stake: int = 8) -> int:
    """Official Balatro 1.0.1o base blind amount by ante and stake (1-2 White, 3-5 Green, 6-8 Purple+)."""
    if ante < 1:
        return 100
    tbl = WHITE_STAKE_BASE_BLINDS if int(stake) <= 2 else (GREEN_STAKE_BASE_BLINDS if int(stake) <= 5 else GOLD_STAKE_BASE_BLINDS)
    if ante in tbl:
        return int(tbl[ante])
    return int(round(tbl[8] * (2.6 ** (ante - 8))))

HAND_ORDER = [
    "Flush Five",
    "Flush House",
    "Five of a Kind",
    "Straight Flush",
    "Four of a Kind",
    "Full House",
    "Flush",
    "Straight",
    "Three of a Kind",
    "Two Pair",
    "Pair",
    "High Card",
]


def _as_dict(val: Any) -> Dict[str, Any]:
    return val if isinstance(val, dict) else {}


@dataclass
class PlayingCard:
    index: int = 0
    sort_id: int = 0
    hidden: bool = False
    rank: Optional[str] = None
    rank_id: int = 0
    suit: Optional[str] = None
    base_chips: int = 0
    bonus_chips: int = 0
    enhancement: str = "none"
    edition: Optional[str] = None
    seal: Optional[str] = None
    debuff: bool = False
    highlighted: bool = False
    forced_selection: bool = False
    played_this_ante: bool = False

    @property
    def is_stone(self) -> bool:
        return (not self.hidden) and self.enhancement == "m_stone"

    @property
    def is_wild(self) -> bool:
        return (not self.hidden) and self.enhancement == "m_wild"

    @property
    def is_steel(self) -> bool:
        return (not self.hidden) and self.enhancement == "m_steel"

    @property
    def is_glass(self) -> bool:
        return (not self.hidden) and self.enhancement == "m_glass"

    @property
    def is_gold(self) -> bool:
        return (not self.hidden) and self.enhancement == "m_gold"

    @property
    def is_lucky(self) -> bool:
        return (not self.hidden) and self.enhancement == "m_lucky"

    @property
    def is_bonus(self) -> bool:
        return (not self.hidden) and self.enhancement == "m_bonus"

    @property
    def is_mult(self) -> bool:
        return (not self.hidden) and self.enhancement == "m_mult"

    def is_face(self, pareidolia: bool = False, ignore_debuff: bool = False) -> bool:
        if self.hidden or self.is_stone:
            return False
        if not ignore_debuff and self.debuff:
            return False
        if pareidolia:
            return True
        return self.rank_id in (11, 12, 13)

    def is_suit(self, suit: str, smeared: bool = False, ignore_debuff: bool = False, flush_calc: bool = True) -> bool:
        if self.hidden or self.is_stone:
            return False
        if not ignore_debuff and self.debuff:
            return False
        if self.is_wild and (not self.debuff or (ignore_debuff and not flush_calc)):
            return True
        if smeared:
            if suit in ("Hearts", "Diamonds"):
                return self.suit in ("Hearts", "Diamonds")
            if suit in ("Spades", "Clubs"):
                return self.suit in ("Spades", "Clubs")
        return self.suit == suit

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "PlayingCard":
        rk = d.get("rank")
        rid = int(d.get("rank_id") or 0)
        if rid == 0 and isinstance(rk, str):
            rid = RANK_TO_ID.get(rk, 0)
        elif rk is None and rid in ID_TO_RANK:
            rk = ID_TO_RANK[rid]
        bchips = int(d.get("base_chips") or 0)
        if bchips == 0 and rid in RANK_BASE_CHIPS:
            bchips = RANK_BASE_CHIPS[rid]
        return cls(
            index=int(d.get("index", 0)),
            sort_id=int(d.get("sort_id", 0)),
            hidden=bool(d.get("hidden", False)),
            rank=rk,
            rank_id=rid,
            suit=d.get("suit"),
            base_chips=bchips,
            bonus_chips=int(d.get("bonus_chips") or 0),
            enhancement=d.get("enhancement") or "none",
            edition=d.get("edition"),
            seal=d.get("seal"),
            debuff=bool(d.get("debuff", False)),
            highlighted=bool(d.get("highlighted", False)),
            forced_selection=bool(d.get("forced_selection", False)),
            played_this_ante=bool(d.get("played_this_ante", False)),
        )


@dataclass
class JokerCard:
    index: int = 0
    sort_id: int = 0
    hidden: bool = False
    key: str = ""
    name: str = ""
    rarity: int = 1
    cost: int = 0
    sell_cost: int = 0
    edition: Optional[str] = None
    eternal: bool = False
    perishable: bool = False
    perish_tally: Optional[int] = None
    rental: bool = False
    debuff: bool = False
    can_sell: bool = True
    ability: Dict[str, Any] = field(default_factory=dict)

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "JokerCard":
        return cls(
            index=int(d.get("index", 0)),
            sort_id=int(d.get("sort_id", 0)),
            hidden=bool(d.get("hidden", False)),
            key=d.get("key") or "",
            name=d.get("name") or "",
            rarity=int(d.get("rarity") or 1),
            cost=int(d.get("cost") or 0),
            sell_cost=int(d.get("sell_cost") or 0),
            edition=d.get("edition"),
            eternal=bool(d.get("eternal", False)),
            perishable=bool(d.get("perishable", False)),
            perish_tally=d.get("perish_tally"),
            rental=bool(d.get("rental", False)),
            debuff=bool(d.get("debuff", False)),
            can_sell=bool(d.get("can_sell", not bool(d.get("eternal", False)))),
            ability=_as_dict(d.get("ability")),
        )


@dataclass
class ConsumableCard:
    index: int = 0
    sort_id: int = 0
    key: str = ""
    set: str = ""
    name: str = ""
    cost: int = 0
    sell_cost: int = 0
    edition: Optional[str] = None
    min_highlighted: int = 0
    max_highlighted: int = 0
    can_use: bool = False

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "ConsumableCard":
        return cls(
            index=int(d.get("index", 0)),
            sort_id=int(d.get("sort_id", 0)),
            key=d.get("key") or "",
            set=d.get("set") or "",
            name=d.get("name") or "",
            cost=int(d.get("cost") or 0),
            sell_cost=int(d.get("sell_cost") or 0),
            edition=d.get("edition"),
            min_highlighted=int(d.get("min_highlighted") or 0),
            max_highlighted=int(d.get("max_highlighted") or 0),
            can_use=bool(d.get("can_use", False)),
        )


@dataclass
class HandInfo:
    name: str
    visible: bool = True
    level: int = 1
    chips: int = 0
    mult: int = 0
    l_chips: int = 0
    l_mult: int = 0
    played: int = 0
    played_this_round: int = 0


@dataclass
class BlindInfo:
    key: str = ""
    name: str = ""
    chips_needed: int = 0
    mult: float = 1.0
    disabled: bool = False
    triggered: bool = False
    hands_sub: int = 0
    discards_sub: int = 0
    debuff: Dict[str, Any] = field(default_factory=dict)
    boss: bool = False
    only_hand: Optional[str] = None


@dataclass
class ShopItem:
    index: int
    sort_id: int
    key: str
    set: str
    name: str
    cost: int
    edition: Optional[str] = None
    can_buy_and_use: bool = False
    rarity: int = 1
    eternal: bool = False
    perishable: bool = False
    perish_tally: Optional[int] = None
    rental: bool = False
    ability: Dict[str, Any] = field(default_factory=dict)
    choose: int = 1
    extra: int = 0
    card: Optional[PlayingCard] = None

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "ShopItem":
        cdict = d.get("card")
        return cls(
            index=int(d.get("index", 0)),
            sort_id=int(d.get("sort_id", 0)),
            key=d.get("key") or "",
            set=d.get("set") or "",
            name=d.get("name") or "",
            cost=int(d.get("cost") or 0),
            edition=d.get("edition"),
            can_buy_and_use=bool(d.get("can_buy_and_use", False)),
            rarity=int(d.get("rarity") or 1),
            eternal=bool(d.get("eternal", False)),
            perishable=bool(d.get("perishable", False)),
            perish_tally=d.get("perish_tally"),
            rental=bool(d.get("rental", False)),
            ability=_as_dict(d.get("ability")),
            choose=int(d.get("choose") or 1),
            extra=int(d.get("extra") or 0),
            card=PlayingCard.from_dict(cdict) if isinstance(cdict, dict) else None,
        )


@dataclass
class GameState:
    raw: Dict[str, Any]
    state: int
    state_name: str
    stage: int
    ready: bool
    profile: int
    profile_name: str
    profile_streak: int
    profile_best_streak: int
    won: bool
    game_over: bool
    seeded: bool
    deck: str
    stake: int
    ante: int
    round: int
    money: int
    bankrupt_at: int
    interest_cap: int
    interest_amount: int
    skips: int
    probabilities_normal: float
    tarots_used: int
    starting_deck_size: int
    chips: float
    round_eval_dollars: int
    hands_left: int
    discards_left: int
    hands_played: int
    discards_used: int
    jokers_purchased: int
    hand_size: int
    joker_slots: int
    consumable_slots: int
    blind_on_deck: str
    boss_rerolled: bool
    blind: BlindInfo
    blind_choices: Dict[str, Dict[str, Any]]
    hand: List[PlayingCard]
    jokers: List[JokerCard]
    consumables: List[ConsumableCard]
    hands: Dict[str, HandInfo]
    hands_played_this_round: List[str]
    vouchers: List[str]
    tags: List[str]
    targets: Dict[str, Any]
    shop_jokers: List[ShopItem]
    shop_vouchers: List[ShopItem]
    shop_boosters: List[ShopItem]
    reroll_cost: int
    free_rerolls: int
    pack_cards: List[Dict[str, Any]]
    pack_choices_left: int
    pack_type: str
    remaining_deck: List[PlayingCard]
    full_deck: List[PlayingCard]
    total_hands_played: int = 0
    last_tarot_planet: Optional[str] = None
    ecto_minus: int = 1
    known_jokers: List[JokerCard] = field(default_factory=list)
    acorn_assignments: List[Any] = field(default_factory=list)
    base_hands: int = 0
    base_discards: int = 0

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "GameState":
        bdict = _as_dict(d.get("blind"))
        blind = BlindInfo(
            key=bdict.get("key") or "",
            name=bdict.get("name") or "",
            chips_needed=int(bdict.get("chips_needed") or 0),
            mult=float(bdict.get("mult") or 1.0),
            disabled=bool(bdict.get("disabled", False)),
            triggered=bool(bdict.get("triggered", False)),
            hands_sub=int(bdict.get("hands_sub") or 0),
            discards_sub=int(bdict.get("discards_sub") or 0),
            debuff=_as_dict(bdict.get("debuff")),
            boss=bool(bdict.get("boss", False)),
            only_hand=bdict.get("only_hand"),
        )
        hands_raw = _as_dict(d.get("hands"))
        hands = {
            k: HandInfo(
                name=k,
                visible=bool(v.get("visible", True)),
                level=int(v.get("level") or 1),
                chips=int(v.get("chips") or 0),
                mult=int(v.get("mult") or 0),
                l_chips=int(v.get("l_chips") or 0),
                l_mult=int(v.get("l_mult") or 0),
                played=int(v.get("played") or 0),
                played_this_round=int(v.get("played_this_round") or 0),
            )
            for k, v in hands_raw.items()
            if isinstance(v, dict)
        }
        shop_raw = _as_dict(d.get("shop"))
        pack_raw = _as_dict(d.get("pack"))
        state_name_str = str(d.get("state_name") or "UNKNOWN")
        game_over_flag = bool(d.get("game_over", False)) or state_name_str == "GAME_OVER"
        won_flag = bool(d.get("won", False)) and not game_over_flag
        parsed_jokers = [JokerCard.from_dict(x) for x in (d.get("jokers") or [])]
        parsed_targets = dict(_as_dict(d.get("current_round_targets")))
        if not parsed_targets.get("to_do_hand"):
            for pj in parsed_jokers:
                if not pj.hidden and not pj.debuff and pj.key == "j_todo_list":
                    tdh = pj.ability.get("to_do_poker_hand")
                    if tdh:
                        parsed_targets["to_do_hand"] = str(tdh)
                        break
        return cls(
            raw=d,
            state=int(d.get("state", -1)),
            state_name=state_name_str,
            stage=int(d.get("stage", -1)),
            ready=bool(d.get("ready", False)),
            profile=int(d.get("profile") or 1),
            profile_name=str(d.get("profile_name") or ""),
            profile_streak=int(d.get("profile_streak") or 0),
            profile_best_streak=int(d.get("profile_best_streak") or 0),
            won=won_flag,
            game_over=game_over_flag,
            seeded=bool(d.get("seeded", False)),
            deck=str(d.get("deck") or ""),
            stake=int(d.get("stake") or 1),
            ante=int(d["ante"]) if d.get("ante") is not None else 1,
            round=int(d.get("round") or 0),
            money=int(d.get("money") or 0),
            bankrupt_at=int(d.get("bankrupt_at") or 0),
            interest_cap=int(d.get("interest_cap") or 25),
            interest_amount=int(d.get("interest_amount") or 1),
            skips=int(d.get("skips") or 0),
            probabilities_normal=float(d.get("probabilities_normal") or 1.0),
            tarots_used=int(d.get("tarots_used") or 0),
            starting_deck_size=int(d.get("starting_deck_size") or 52),
            chips=float(d.get("chips") or 0.0),
            round_eval_dollars=int(d.get("round_eval_dollars") or 0),
            hands_left=int(d.get("hands_left") or 0),
            discards_left=int(d.get("discards_left") or 0),
            hands_played=int(d.get("hands_played") or 0),
            discards_used=int(d.get("discards_used") or 0),
            jokers_purchased=int(d.get("jokers_purchased") or 0),
            hand_size=int(d.get("hand_size") or 8),
            joker_slots=int(d.get("joker_slots") or 5),
            consumable_slots=int(d.get("consumable_slots") or 2),
            blind_on_deck=str(d.get("blind_on_deck") or "Small"),
            boss_rerolled=bool(d.get("boss_rerolled", False)),
            blind=blind,
            blind_choices=_as_dict(d.get("blind_choices")),
            hand=[PlayingCard.from_dict(x) for x in (d.get("hand") or [])],
            jokers=parsed_jokers,
            consumables=[ConsumableCard.from_dict(x) for x in (d.get("consumables") or [])],
            hands=hands,
            hands_played_this_round=list(d.get("hands_played_this_round") or []),
            vouchers=list(d.get("vouchers") or []),
            tags=list(d.get("tags") or []),
            targets=parsed_targets,
            shop_jokers=[ShopItem.from_dict(x) for x in (shop_raw.get("jokers") or [])],
            shop_vouchers=[ShopItem.from_dict(x) for x in (shop_raw.get("vouchers") or [])],
            shop_boosters=[ShopItem.from_dict(x) for x in (shop_raw.get("boosters") or [])],
            reroll_cost=(
                int(shop_raw["reroll_cost"])
                if shop_raw.get("reroll_cost") is not None
                else (int(d["reroll_cost"]) if d.get("reroll_cost") is not None else 5)
            ),
            free_rerolls=(
                int(shop_raw["free_rerolls"])
                if shop_raw.get("free_rerolls") is not None
                else (int(d["free_rerolls"]) if d.get("free_rerolls") is not None else 0)
            ),
            pack_cards=list(pack_raw.get("cards") or []),
            pack_choices_left=int(pack_raw.get("choices_left") or 0),
            pack_type=str(pack_raw.get("type") or ""),
            remaining_deck=[PlayingCard.from_dict(x) for x in (d.get("remaining_deck") or [])],
            full_deck=[PlayingCard.from_dict(x) for x in (d.get("full_deck") or [])],
            total_hands_played=int(d.get("total_hands_played") or d.get("hands_played") or 0),
            last_tarot_planet=d.get("last_tarot_planet"),
            ecto_minus=max(1, int(d.get("ecto_minus") or 1)),
            base_hands=int(d.get("base_hands") or 0),
            base_discards=int(d.get("base_discards") or 0),
        )

    def get_todo_hand(self) -> Optional[str]:
        th = (self.targets or {}).get("to_do_hand")
        if th:
            return str(th)
        for j in self.jokers:
            if not j.hidden and not j.debuff and j.key == "j_todo_list":
                jh = j.ability.get("to_do_poker_hand")
                if jh:
                    return str(jh)
        return None

    def has_joker(self, key: str) -> bool:
        return any((not j.hidden and not j.debuff and j.key == key) for j in self.jokers)

    def has_voucher(self, key: str) -> bool:
        return key in self.vouchers

    def effective_blind_active(self) -> bool:
        return bool(self.blind.key and self.blind.boss and not self.blind.disabled)
