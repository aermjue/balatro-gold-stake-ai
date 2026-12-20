"""Exact Balatro 1.0.1o poker hand evaluator (evaluate_poker_hand)."""
from __future__ import annotations

from typing import Dict, List, Optional, Tuple

from balatro_ai.engine.cards import HAND_ORDER, PlayingCard, SUITS


def _get_id(card: PlayingCard) -> int:
    if card.is_stone or card.hidden:
        return -1000
    return card.rank_id


def _get_nominal(card: PlayingCard) -> float:
    if card.is_stone or card.hidden:
        return -1000.0
    # Matches Card:get_nominal() for tie-breaking High Card
    return float(card.base_chips) + (card.rank_id * 0.01)


def _get_x_same(num: int, hand: List[PlayingCard]) -> List[List[PlayingCard]]:
    vals: Dict[int, List[PlayingCard]] = {}
    for i in range(len(hand) - 1, -1, -1):
        id_i = _get_id(hand[i])
        if id_i < 2 or id_i > 14:
            continue
        curr = [hand[i]]
        for j in range(len(hand)):
            if i != j and _get_id(hand[j]) == id_i:
                curr.append(hand[j])
        if len(curr) == num:
            vals[id_i] = curr
    ret: List[List[PlayingCard]] = []
    for rid in range(14, 1, -1):
        if rid in vals:
            ret.append(vals[rid])
    return ret


def _get_flush(hand: List[PlayingCard], four_fingers: bool = False, smeared: bool = False) -> List[List[PlayingCard]]:
    min_len = 4 if four_fingers else 5
    if len(hand) > 5 or len(hand) < min_len:
        return []
    for suit in SUITS:
        t: List[PlayingCard] = []
        for c in hand:
            if c.is_suit(suit, smeared=smeared, ignore_debuff=True):
                t.append(c)
        if len(t) >= min_len:
            return [t]
    return []


def _get_straight(hand: List[PlayingCard], four_fingers: bool = False, shortcut: bool = False) -> List[List[PlayingCard]]:
    min_len = 4 if four_fingers else 5
    if len(hand) > 5 or len(hand) < min_len:
        return []
    ids: Dict[int, List[PlayingCard]] = {}
    for c in hand:
        cid = _get_id(c)
        if 1 < cid < 15:
            ids.setdefault(cid, []).append(c)

    t: List[PlayingCard] = []
    straight_length = 0
    straight = False
    skipped_rank = False
    for j in range(1, 15):
        lookup = 14 if j == 1 else j
        if lookup in ids:
            straight_length += 1
            skipped_rank = False
            t.extend(ids[lookup])
        elif shortcut and not skipped_rank and j != 14:
            skipped_rank = True
        else:
            straight_length = 0
            skipped_rank = False
            if not straight:
                t = []
            if straight:
                break
        if straight_length >= min_len:
            straight = True
    if not straight:
        return []
    return [t]


def _get_highest(hand: List[PlayingCard]) -> List[List[PlayingCard]]:
    if not hand:
        return []
    highest = hand[0]
    for c in hand[1:]:
        if _get_nominal(c) > _get_nominal(highest):
            highest = c
    return [[highest]]


def _get_straight_from_ids(
    ids: Dict[int, List[PlayingCard]],
    hand_len: int,
    four_fingers: bool = False,
    shortcut: bool = False,
) -> List[List[PlayingCard]]:
    min_len = 4 if four_fingers else 5
    if hand_len > 5 or hand_len < min_len:
        return []
    t: List[PlayingCard] = []
    straight_length = 0
    straight = False
    skipped_rank = False
    for j in range(1, 15):
        lookup = 14 if j == 1 else j
        if lookup in ids:
            straight_length += 1
            skipped_rank = False
            t.extend(ids[lookup])
        elif shortcut and not skipped_rank and j != 14:
            skipped_rank = True
        else:
            straight_length = 0
            skipped_rank = False
            if not straight:
                t = []
            if straight:
                break
        if straight_length >= min_len:
            straight = True
    if not straight:
        return []
    return [t]


def evaluate_poker_hand(
    hand: List[PlayingCard],
    four_fingers: bool = False,
    shortcut: bool = False,
    smeared: bool = False,
    splash: bool = False,
    mark_hidden_faces: bool = False,
) -> Tuple[str, List[PlayingCard], Dict[str, List[List[PlayingCard]]]]:
    """Return (hand_name, scoring_cards_in_hand_order, poker_hands_dict)."""
    results: Dict[str, List[List[PlayingCard]]] = {name: [] for name in HAND_ORDER}
    n_hand = len(hand)
    if n_hand == 0:
        return "High Card", [], results

    # Single-pass rank bucketing (descending rank_id 14..2) + highest card tracking
    buckets: Dict[int, List[PlayingCard]] = {}
    highest: PlayingCard = hand[0]
    if highest.enhancement == "m_stone":
        best_nom = -1000.0
    elif highest.hidden:
        best_nom = 10.11 if mark_hidden_faces else -500.0
    else:
        best_nom = highest.base_chips + highest.rank_id * 0.01
    for c in hand:
        enh = c.enhancement
        is_st = (enh == "m_stone")
        if not c.hidden and not is_st:
            rid = c.rank_id
            if 2 <= rid <= 14:
                grp = buckets.get(rid)
                if grp is None:
                    buckets[rid] = [c]
                else:
                    grp.append(c)
            nom = c.base_chips + rid * 0.01
        elif is_st:
            nom = -1000.0
        else:
            nom = 10.11 if mark_hidden_faces else -500.0
        if nom > best_nom:
            best_nom = nom
            highest = c

    p5: List[List[PlayingCard]] = []
    p4: List[List[PlayingCard]] = []
    p3: List[List[PlayingCard]] = []
    p2: List[List[PlayingCard]] = []
    for rid in sorted(buckets.keys(), reverse=True):
        grp = buckets[rid]
        glen = len(grp)
        if glen == 5:
            p5.append(grp)
        elif glen == 4:
            p4.append(grp)
        elif glen == 3:
            p3.append(grp)
        elif glen == 2:
            p2.append(grp)

    min_len = 4 if four_fingers else 5
    if min_len <= n_hand <= 5:
        pflush = _get_flush(hand, four_fingers=four_fingers, smeared=smeared)
        pstraight = _get_straight_from_ids(buckets, n_hand, four_fingers=four_fingers, shortcut=shortcut)
    else:
        pflush = []
        pstraight = []
    phighest = [[highest]]

    top_name: Optional[str] = None
    top_cards: List[PlayingCard] = []

    if p5 and pflush:
        results["Flush Five"] = p5
        if top_name is None:
            top_name, top_cards = "Flush Five", p5[0]

    if p3 and p2 and pflush:
        fh = list(p3[0]) + list(p2[0])
        results["Flush House"] = [fh]
        if top_name is None:
            top_name, top_cards = "Flush House", fh

    if p5:
        results["Five of a Kind"] = p5
        if top_name is None:
            top_name, top_cards = "Five of a Kind", p5[0]

    if pflush and pstraight:
        ret = list(pflush[0])
        seen = {id(c) for c in ret}
        for c in pstraight[0]:
            if id(c) not in seen:
                ret.append(c)
                seen.add(id(c))
        results["Straight Flush"] = [ret]
        if top_name is None:
            top_name, top_cards = "Straight Flush", ret

    if p4:
        results["Four of a Kind"] = p4
        if top_name is None:
            top_name, top_cards = "Four of a Kind", p4[0]

    if p3 and p2:
        fh = list(p3[0]) + list(p2[0])
        results["Full House"] = [fh]
        if top_name is None:
            top_name, top_cards = "Full House", fh

    if pflush:
        results["Flush"] = pflush
        if top_name is None:
            top_name, top_cards = "Flush", pflush[0]

    if pstraight:
        results["Straight"] = pstraight
        if top_name is None:
            top_name, top_cards = "Straight", pstraight[0]

    if p3:
        results["Three of a Kind"] = p3
        if top_name is None:
            top_name, top_cards = "Three of a Kind", p3[0]

    if len(p2) == 2 or (len(p3) == 1 and len(p2) == 1):
        fh_2a = p2[0]
        fh_2b = p2[1] if len(p2) > 1 else p3[0]
        tp = list(fh_2a) + list(fh_2b)
        results["Two Pair"] = [tp]
        if top_name is None:
            top_name, top_cards = "Two Pair", tp

    if p2:
        results["Pair"] = p2
        if top_name is None:
            top_name, top_cards = "Pair", p2[0]

    if phighest:
        results["High Card"] = phighest
        if top_name is None:
            top_name, top_cards = "High Card", phighest[0]

    # Exact Balatro containment logic from misc_functions.lua
    if results["Five of a Kind"]:
        results["Four of a Kind"] = [results["Five of a Kind"][0][:4]]
    if results["Four of a Kind"]:
        results["Three of a Kind"] = [results["Four of a Kind"][0][:3]]
    if results["Three of a Kind"]:
        results["Pair"] = [results["Three of a Kind"][0][:2]]

    if top_name is None:
        return "High Card", [], results

    if splash:
        scoring_hand = list(hand)
    else:
        scoring_set = {id(c) for c in top_cards}
        scoring_hand = [c for c in hand if (id(c) in scoring_set or c.enhancement == "m_stone")]

    return top_name, scoring_hand, results
