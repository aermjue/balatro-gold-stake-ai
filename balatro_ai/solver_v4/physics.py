"""Pure Balatro 1.0.1o V4 macro physics transitions, exact chance expansions, and liquid cash math."""
from __future__ import annotations

import copy
import itertools
import math
from typing import Any, Dict, List, Optional, Sequence, Tuple

from balatro_ai.engine.cards import (
    HAND_ORDER,
    ID_TO_RANK,
    RANK_BASE_CHIPS,
    SUITS,
    GameState,
    JokerCard,
    PlayingCard,
    ShopItem,
)
from balatro_ai.engine.joker_metadata import BLUEPRINT_INCOMPATIBLE_KEYS
from balatro_ai.sim.catalog import BLINDS, JOKERS, PLANETS, SPECTRALS
from balatro_ai.solver_v2.fast_sim import next_blind_info
from balatro_ai.solver_v2.semantics import (
    HAND_TO_PLANET,
    PLANET_HAND_MAP,
    _resolve_copier_target,
    effective_interest_cap,
    expected_joker_econ_per_round,
    infer_primary_hand,
)
from balatro_ai.solver_v2.transitions import (
    _HAND_ONLY_KEYS,
    _JOKER_ROLE,
    _ante_chips,
    _apply_joker_passives,
    _card_copy_q,
    _destroy_and_sync,
    _eligible_jokers,
    _hypergeom_hit,
    _joker_spawn_branches,
    _level_hand_cow,
    _live_jk,
    _make_cons_card,
    _mut_j,
    _no_future_rounds,
    _pop_consumable,
    _refresh_card_debuff,
    _reindex_wh,
    _remove_shop_item,
    _reset_dk,
    _round_cards_seen,
    _scale_joker,
    _sync_deck_edits,
    _sync_jokers,
    _synth_temp_hand,
    apply_hand_tarot_preview,
    apply_sell_consumable,
    apply_use_held_consumable,
    expand_consumable_eval_branches,
    expand_hand_preview_branches,
    is_legal_payment,
)

# Econ jokers that appreciate sell_cost or generate non-cash value (tarots, free rerolls, etc.),
# NEVER direct liquid cash at round end.
NON_LIQUID_ECON_KEYS: frozenset[str] = frozenset({
    "j_egg",
    "j_gift",
    "j_cartomancer",
    "j_chaos",
    "j_perkeo",
    "j_vagabond",
    "j_astronomer",
    "j_midas_mask",
    "j_hallucination",
    "j_riff_raff",
    "j_sixth_sense",
    "j_diet_cola",
})

_JUDGEMENT_RARITY_WEIGHTS: Tuple[Tuple[int, float], ...] = (
    (1, 0.70),
    (2, 0.25),
    (3, 0.05),
)


def effective_base_hands(state: GameState) -> int:
    """Return true base hands per round (always >= 1)."""
    raw_bh = int(state.base_hands or 0)
    if raw_bh > 0:
        return raw_bh
    vset = set(state.vouchers)
    live_troub = sum(1 for j in state.jokers if not j.hidden and not j.debuff and j.key == "j_troubadour")
    return max(
        1,
        4
        + int(state.deck == "b_blue")
        - int(state.deck == "b_black")
        + int("v_grabber" in vset)
        + int("v_nacho_tong" in vset)
        - int("v_hieroglyph" in vset)
        - live_troub,
    )


def effective_base_discards(state: GameState) -> int:
    """Return true base discards per round, strictly preserving `0` after `v_petroglyph`."""
    raw_bd = int(state.base_discards or 0)
    if raw_bd > 0:
        return raw_bd
    # Any live/sim state has base_hands > 0, and any state with v_petroglyph can legally reach 0 discards.
    if ("v_petroglyph" in state.vouchers) or (int(state.base_hands or 0) > 0):
        return 0
    # Fallback only for legacy uninitialized fixtures (base_hands == 0 and base_discards == 0, no Petroglyph).
    vset = set(state.vouchers)
    drunk = sum(1 for j in state.jokers if not j.hidden and not j.debuff and j.key == "j_drunkard")
    andy = sum(1 for j in state.jokers if not j.hidden and not j.debuff and j.key == "j_merry_andy")
    return max(
        0,
        (2 if int(state.stake) >= 5 else 3)
        + int(state.deck == "b_red")
        + int("v_wasteful" in vset)
        + int("v_recyclomancy" in vset)
        + drunk
        + 3 * andy,
    )


def temperance_payout_v4(state: GameState) -> int:
    """Exact Balatro 1.0.1o Temperance payout: sums ALL owned jokers (including debuffed/perished), capped at $50."""
    return min(50, sum(max(0, int(j.sell_cost)) for j in state.jokers))


def observatory_xmult(state: GameState, hand_name: Optional[str] = None) -> float:
    """Return exact `1.5 ** n` Mult multiplier from `v_observatory` held Planets matching `hand_name`."""
    if not state.has_voucher("v_observatory") or not state.consumables:
        return 1.0
    ph = hand_name if hand_name else infer_primary_hand(state)[0]
    cnt = sum(1 for c in state.consumables if c.set == "Planet" and PLANET_HAND_MAP.get(c.key) == ph)
    return float(1.5 ** cnt) if cnt > 0 else 1.0


def _count_live_key_with_copiers(jokers: Sequence[JokerCard], target_key: str) -> int:
    cnt = 0
    for j in jokers:
        if j.hidden or j.debuff:
            continue
        if j.key == target_key:
            cnt += 1
        elif j.key in ("j_blueprint", "j_brainstorm"):
            tgt = _resolve_copier_target(j, jokers)
            if tgt is not None and not tgt.hidden and not tgt.debuff and tgt.key == target_key:
                cnt += 1
    return cnt


def _count_live_key_invariant(jokers: Sequence[JokerCard], target_key: str) -> int:
    """Order-invariant live count of `target_key` including Blueprint/Brainstorm copies (positional if hidden)."""
    base = sum(1 for j in jokers if not j.hidden and not j.debuff and j.key == target_key)
    if base <= 0 or target_key in BLUEPRINT_INCOMPATIBLE_KEYS:
        return base
    if any(j.hidden for j in jokers):
        return _count_live_key_with_copiers(jokers, target_key)
    n_cp = sum(1 for j in jokers if not j.hidden and not j.debuff and j.key in ("j_blueprint", "j_brainstorm"))
    return base + n_cp


def expected_joker_liquid_cash(j: JokerCard, state: GameState, *, slot: Optional[str] = None) -> float:
    """Return true per-round liquid cash generated by a single Joker (excludes Egg/Gift & non-cash generators)."""
    if j.debuff or j.hidden:
        return 0.0
    if j.key in ("j_blueprint", "j_brainstorm"):
        if any(o.hidden for o in state.jokers):
            eff = _resolve_copier_target(j, state.jokers)
        else:
            compat = [
                o
                for o in state.jokers
                if not o.debuff
                and not o.hidden
                and o.key not in ("j_blueprint", "j_brainstorm")
                and o.key not in BLUEPRINT_INCOMPATIBLE_KEYS
            ]
            return max((expected_joker_liquid_cash(o, state, slot=slot) for o in compat), default=0.0)
    else:
        eff = j
    if eff is None or eff.debuff or eff.hidden:
        return 0.0
    k = eff.key
    if k in NON_LIQUID_ECON_KEYS or k == "j_to_the_moon":
        return 0.0
    if k == "j_golden":
        return 4.0
    if k == "j_rocket":
        ab = eff.ability if isinstance(eff.ability, dict) else {}
        ex = ab.get("extra")
        raw_d = ex.get("dollars", 1) if isinstance(ex, dict) else (ab.get("dollars", 1) or 1)
        inc_d = ex.get("increase", 2) if isinstance(ex, dict) else (ab.get("increase", 2) or 2)
        eff_slot = slot if slot is not None else next_blind_info(state)[0]
        base_d = max(0.0, float(raw_d if raw_d is not None else 1.0))
        boss_inc = max(0.0, float(inc_d if inc_d is not None else 2.0)) if eff_slot == "Boss" else 0.0
        return base_d + boss_inc
    if k == "j_matador":
        eff_slot = slot if slot is not None else next_blind_info(state)[0]
        return 1.5 if eff_slot == "Boss" else 0.0
    if k in ("j_delayed_grat", "j_mail", "j_trading", "j_faceless"):
        if any(not o.hidden and not o.debuff and o.key == "j_burglar" for o in state.jokers):
            return 0.0
        disc = effective_base_discards(state)
        if disc <= 0:
            return 0.0
        if k == "j_delayed_grat":
            ph = infer_primary_hand(state)[0]
            return 2.0 * float(disc) * (0.35 if ph in ("Flush", "Straight", "Full House") else 0.65)
        return max(0.0, float(expected_joker_econ_per_round(eff, state)))
    return max(0.0, float(expected_joker_econ_per_round(eff, state)))


def expected_sell_value_appreciation_per_round(state: GameState) -> float:
    """Return per-round sell_cost appreciation from live `j_egg` and `j_gift` (separate from liquid cash)."""
    total = 0.0
    n_items = len(state.jokers) + len(state.consumables)
    for j in state.jokers:
        if j.hidden or j.debuff:
            continue
        if j.key == "j_egg":
            ab = j.ability if isinstance(j.ability, dict) else {}
            ex = ab.get("extra", 3)
            val = float(ex) if isinstance(ex, (int, float)) and not isinstance(ex, bool) else 3.0
            total += max(0.0, val)
        elif j.key == "j_gift":
            total += float(n_items)
    return total


def ox_wipes_cash_v4(st: GameState, slot: str) -> bool:
    """Return True iff facing active `bl_ox` whose cash-wipe trigger matches `infer_primary_hand(st)`."""
    in_hand = st.state_name == "SELECTING_HAND"
    if not (slot == "Boss" or (in_hand and bool(st.blind.boss))):
        return False
    if in_hand:
        boss_key = str(st.blind.key or "")
    else:
        bc = st.blind_choices or {}
        boss_bc = bc.get("Boss") if isinstance(bc.get("Boss"), dict) else {}
        boss_key = str(boss_bc.get("key") or st.blind.key or "")
    if boss_key != "bl_ox" or st.has_joker("j_chicot"):
        return False
    if st.blind.boss and st.blind.key == "bl_ox" and st.blind.disabled:
        return False
    most_played = str((st.targets or {}).get("most_played_poker_hand") or st.blind.only_hand or "")
    if not most_played and st.hands:
        best_p = 0
        for hn in HAND_ORDER:
            hi = st.hands.get(hn)
            if hi is not None and int(hi.played or 0) > best_p:
                best_p = int(hi.played or 0)
                most_played = hn
    return bool(most_played) and most_played == infer_primary_hand(st)[0]


def expected_liquid_cash_per_round(
    state: GameState,
    *,
    slot: Optional[str] = None,
    hands_saved: float = 0.0,
) -> float:
    """Expected net liquid cash payout per round (excludes Egg/Gift sell_cost growth & non-cash generators)."""
    if slot is None:
        eff_slot, _, boss_key, _, _ = next_blind_info(state)
    else:
        eff_slot = slot
        bc = state.blind_choices or {}
        boss_bc = bc.get("Boss") if isinstance(bc.get("Boss"), dict) else {}
        boss_key = str(boss_bc.get("key") or (state.blind.key if state.blind.boss else "") or "")
    if eff_slot == "Small":
        base_cash = 0.0 if int(state.stake) >= 2 else 3.0
    elif eff_slot == "Big":
        base_cash = 4.0
    else:
        base_cash = float(BLINDS.get(boss_key, {}).get("dollars", 5) or (8 if boss_key.startswith("bl_final_") else 5))

    rent_cnt = sum(1 for j in state.jokers if j.rental)
    rent_cost = 3.0 * float(rent_cnt)
    cap = effective_interest_cap(state)
    eff_m = int(state.money) - int(rent_cost)
    ttm = sum(1 for j in state.jokers if not j.debuff and not j.hidden and j.key == "j_to_the_moon")
    if state.deck == "b_green" or cap <= 0 or eff_m < 5:
        interest = 0.0
    else:
        interest = float(min(cap // 5, eff_m // 5) * max(1 + ttm, int(state.interest_amount or 1)))

    joker_liquid = min(25.0, sum(expected_joker_liquid_cash(j, state, slot=eff_slot) for j in state.jokers))
    gold_cnt = sum(1 for c in state.full_deck if not c.hidden and not c.debuff and c.is_gold)
    n_mime = _count_live_key_invariant(state.jokers, "j_mime")
    gold_cash = (
        3.0 * gold_cnt * min(1.0, float(state.hand_size or 8) / max(1, len(state.full_deck))) * 0.75 * (1 + n_mime)
        if gold_cnt > 0
        else 0.0
    )
    hs_bonus = max(0.0, float(hands_saved)) * (2.0 if state.deck == "b_green" else 1.0)
    return float(base_cash + interest + joker_liquid + gold_cash + hs_bonus - rent_cost)


def expand_immolate_branches(
    state: GameState,
    *,
    item: Optional[ShopItem] = None,
    in_pack: bool = False,
) -> List[Tuple[float, GameState]]:
    """Exact 4-branch destroy-5 + `+$20` preview for `c_immolate` (shop buy-preview and pack/in-round)."""
    if item is not None:
        if item.set not in ("Spectral", "Tarot") or not is_legal_payment(state, item.cost):
            return []
        if item.edition != "negative" and len(state.consumables) >= int(state.consumable_slots):
            return []
        s0 = copy.copy(state)
        s0.money = int(state.money) - int(item.cost)
        s0.shop_jokers = _remove_shop_item(state.shop_jokers, item)
    else:
        s0 = state

    is_tmp = not bool(s0.hand)
    wh = _synth_temp_hand(s0) if is_tmp else list(s0.hand)
    if not wh:
        return []
    H = len(wh)
    if not is_tmp and s0.state_name == "SELECTING_HAND" and H <= 5:
        return []

    k_drop = min(5, H)
    if H <= k_drop:
        s = copy.copy(s0)
        jl, cp = list(s0.jokers), set()
        s.money = int(s0.money) + 20
        nwh = _destroy_and_sync(s, jl, cp, wh, range(H), added=(), is_temp=is_tmp)
        if not is_tmp:
            s.hand = _reindex_wh(nwh, s0.hand)
        s.jokers = jl
        if in_pack:
            s.pack_choices_left = max(0, int(s0.pack_choices_left) - 1)
            if s.pack_choices_left <= 0 and s.state_name != "SELECTING_HAND":
                s.hand = []
        return [(1.0, s)]

    (ph, ds), jks = infer_primary_hand(s0), _live_jk(s0)
    ord_h = sorted(range(H), key=lambda i: _card_copy_q(wh[i], s0, ph, ds, jks))
    den = float(H * (H - 1))
    p_both = (k_drop * (k_drop - 1)) / den
    p_one = (k_drop * (H - k_drop)) / den
    p_none = ((H - k_drop) * (H - k_drop - 1)) / den

    specs = (
        (p_both, [ord_h[-1], ord_h[-2], *ord_h[: k_drop - 2]]),
        (p_one, [ord_h[-1], *ord_h[: k_drop - 1]]),
        (p_one, [ord_h[-2], *ord_h[: k_drop - 1]]),
        (p_none, ord_h[:k_drop]),
    )
    out: List[Tuple[float, GameState]] = []
    for w_d, d_idx in specs:
        if w_d <= 1e-12:
            continue
        s = copy.copy(s0)
        jl, cp = list(s0.jokers), set()
        s.money = int(s0.money) + 20
        nwh = _destroy_and_sync(s, jl, cp, wh, d_idx, added=(), is_temp=is_tmp)
        if not is_tmp:
            s.hand = _reindex_wh(nwh, s0.hand)
        s.jokers = jl
        if in_pack:
            s.pack_choices_left = max(0, int(s0.pack_choices_left) - 1)
            if s.pack_choices_left <= 0 and s.state_name != "SELECTING_HAND":
                s.hand = []
        out.append((w_d, s))
    return out


def expand_sigil_ouija_uniform(
    state: GameState,
    key: str,
    *,
    item: Optional[ShopItem] = None,
    in_pack: bool = False,
) -> List[Tuple[float, GameState]]:
    """Exact uniform 4-suit (`1/4` each) for `c_sigil` and uniform 13-rank (`1/13` each) for `c_ouija`."""
    if key not in ("c_sigil", "c_ouija"):
        return []
    if item is not None:
        if item.set not in ("Spectral", "Tarot") or not is_legal_payment(state, item.cost):
            return []
        if item.edition != "negative" and len(state.consumables) >= int(state.consumable_slots):
            return []
        s0 = copy.copy(state)
        s0.money = int(state.money) - int(item.cost)
        s0.shop_jokers = _remove_shop_item(state.shop_jokers, item)
    else:
        s0 = state

    is_tmp = not bool(s0.hand)
    wh = _synth_temp_hand(s0) if is_tmp else list(s0.hand)
    if not wh:
        return []

    out: List[Tuple[float, GameState]] = []
    if key == "c_sigil":
        w = 0.25
        for suit in SUITS:
            s = copy.copy(s0)
            nh = [copy.copy(c) for c in wh]
            for c in nh:
                c.suit = suit
                _refresh_card_debuff(s, c)
            _sync_deck_edits(s, wh, nh, range(len(nh)), is_temp=is_tmp)
            if not is_tmp:
                s.hand = _reindex_wh(nh, s0.hand)
            if in_pack:
                s.pack_choices_left = max(0, int(s0.pack_choices_left) - 1)
                if s.pack_choices_left <= 0 and s.state_name != "SELECTING_HAND":
                    s.hand = []
            out.append((w, s))
        return out

    w = 1.0 / 13.0
    for rk in range(2, 15):
        s = copy.copy(s0)
        nh = [copy.copy(c) for c in wh]
        for c in nh:
            c.rank_id = rk
            c.rank = ID_TO_RANK[rk]
            c.base_chips = RANK_BASE_CHIPS[rk]
            _refresh_card_debuff(s, c)
        s.hand_size = max(1, int(s0.hand_size) - 1)
        _sync_deck_edits(s, wh, nh, range(len(nh)), is_temp=is_tmp)
        if not is_tmp:
            s.hand = _reindex_wh(nh, s0.hand)
        if in_pack:
            s.pack_choices_left = max(0, int(s0.pack_choices_left) - 1)
            if s.pack_choices_left <= 0 and s.state_name != "SELECTING_HAND":
                s.hand = []
        out.append((w, s))
    return out


def _stratified_pool_picks(pool: Sequence[str], w_tot: float, k_target: int) -> List[Tuple[float, str]]:
    """Deterministic role-and-cost-stratified representative picks summing strictly to `w_tot`."""
    if not pool or k_target <= 0 or w_tot <= 0.0:
        return []
    ordered = sorted(
        pool,
        key=lambda jk: (_JOKER_ROLE.get(jk, 4), int(JOKERS.get(jk, {}).get("cost", 4) or 4), jk),
    )
    n = len(ordered)
    if n <= k_target:
        w = w_tot / float(n)
        return [(w, jk) for jk in ordered]
    picks = [ordered[int((i + 0.5) * n / k_target)] for i in range(k_target)]
    w = w_tot / float(len(picks))
    return [(w, jk) for jk in picks]


def expand_judgement_stratified(
    state: GameState,
    base_state_after_use: GameState,
    n_samples: int = 20,
) -> List[Tuple[float, GameState]]:
    """Deterministic stratified rarity-weighted `c_judgement` expansion (Common 70% / Uncommon 25% / Rare 5%)."""
    if len(state.jokers) >= int(state.joker_slots):
        return [(1.0, base_state_after_use)]
    n_tot = max(3, int(n_samples))
    n_rare = 2 if n_tot >= 12 else max(1, int(round(n_tot * 0.05)))
    n_uncommon = max(1, int(round(n_tot * 0.25)))
    n_common = max(1, n_tot - n_uncommon - n_rare)

    counts = {1: n_common, 2: n_uncommon, 3: n_rare}
    w_keys: List[Tuple[float, str]] = []
    for rar, w_rar in _JUDGEMENT_RARITY_WEIGHTS:
        elig = _eligible_jokers(state, rar)
        w_keys.extend(_stratified_pool_picks(elig, w_rar, counts[rar]))

    w_sum = sum(w for w, _ in w_keys)
    if w_sum > 0.0 and abs(w_sum - 1.0) > 1e-9:
        w_keys = [(w / w_sum, k) for w, k in w_keys]
    return _joker_spawn_branches(state, base_state_after_use, w_keys)


def expand_consumable_eval_branches_v4(
    base_state: GameState,
    key: str,
    nxt_raw: GameState,
    spawned_k: int = 0,
    depth: int = 0,
    judgement_samples: int = 20,
) -> List[Tuple[float, GameState]]:
    """V4 stochastic consumable expansion using exact Immolate, uniform Sigil/Ouija, and 20-sample Judgement."""
    if key == "c_judgement":
        return expand_judgement_stratified(base_state, nxt_raw, n_samples=judgement_samples)
    if key == "c_immolate":
        s_pre = _reset_dk(base_state, nxt_raw)
        s_pre.jokers = list(base_state.jokers)
        s_pre.money = int(nxt_raw.money) - 20
        br_im = expand_immolate_branches(s_pre, in_pack=False) or [(1.0, nxt_raw)]
        if not nxt_raw.hand and nxt_raw.state_name != "SELECTING_HAND":
            for _, sb in br_im:
                sb.hand = []
        return br_im
    if key in ("c_sigil", "c_ouija"):
        s_pre = _reset_dk(base_state, nxt_raw)
        s_pre.hand_size = int(base_state.hand_size)
        br_so = expand_sigil_ouija_uniform(s_pre, key, in_pack=False) or [(1.0, nxt_raw)]
        if not nxt_raw.hand and nxt_raw.state_name != "SELECTING_HAND":
            for _, sb in br_so:
                sb.hand = []
        return br_so
    if key == "c_fool":
        prev_last = base_state.last_tarot_planet
        if (
            depth >= 1
            or spawned_k <= 0
            or not prev_last
            or prev_last == "c_fool"
            or base_state.has_joker("j_perkeo")
            or (prev_last in PLANETS and base_state.has_voucher("v_observatory"))
            or (
                prev_last == "c_hermit"
                and (
                    int(nxt_raw.money) < 2
                    or base_state.has_joker("j_vagabond")
                    or (
                        not _no_future_rounds(nxt_raw)
                        and int(nxt_raw.money) < 12
                        and len(nxt_raw.consumables) <= int(nxt_raw.consumable_slots)
                    )
                )
            )
            or (
                prev_last == "c_temperance"
                and not _no_future_rounds(nxt_raw)
                and temperance_payout_v4(nxt_raw) < 10
                and len(nxt_raw.consumables) <= int(nxt_raw.consumable_slots)
            )
        ):
            return [(1.0, nxt_raw)]
        li = len(nxt_raw.consumables) - 1
        if prev_last not in _HAND_ONLY_KEYS:
            used = apply_use_held_consumable(nxt_raw, li)
            if used is not None:
                return expand_consumable_eval_branches_v4(
                    nxt_raw,
                    prev_last,
                    used,
                    max(0, len(used.consumables) - li),
                    depth + 1,
                    judgement_samples=judgement_samples,
                )
            return [(1.0, apply_sell_consumable(nxt_raw, li) or nxt_raw)]
        if prev_last in ("c_justice", "c_chariot"):
            return [(1.0, nxt_raw)]
        s_pop = _pop_consumable(nxt_raw, li)[1]
        if prev_last == "c_immolate":
            return expand_immolate_branches(s_pop, in_pack=False) or [(1.0, nxt_raw)]
        if prev_last in ("c_sigil", "c_ouija"):
            return expand_sigil_ouija_uniform(s_pop, prev_last, in_pack=False) or [(1.0, nxt_raw)]
        p_set = "Spectral" if prev_last in SPECTRALS else "Tarot"
        if not s_pop.hand:
            return expand_hand_preview_branches(s_pop, prev_last, p_set, in_pack=False) or [(1.0, nxt_raw)]
        u = apply_hand_tarot_preview(s_pop, prev_last, p_set)
        return [(1.0, u)] if u is not None else [(1.0, nxt_raw)]
    return expand_consumable_eval_branches(base_state, key, nxt_raw, spawned_k=spawned_k, depth=depth)


def _apply_madness_single_blind(state: GameState) -> List[Tuple[float, GameState]]:
    """Exact uniform non-Eternal `j_madness` trigger for one Small/Big blind using immutable slot UIDs."""
    if not any(not j.hidden and not j.debuff and j.key == "j_madness" for j in state.jokers):
        return [(1.0, state)]

    init_uids = tuple(range(len(state.jokers)))
    cur_states: List[Tuple[float, GameState, Tuple[int, ...], frozenset[int]]] = [
        (1.0, state, init_uids, frozenset())
    ]
    for _ in range(len(state.jokers)):
        next_states: List[Tuple[float, GameState, Tuple[int, ...], frozenset[int]]] = []
        any_fired = False
        for w_cur, st_cur, uids, fired_uids in cur_states:
            m_i = next(
                (
                    idx
                    for idx, j in enumerate(st_cur.jokers)
                    if not j.hidden and not j.debuff and j.key == "j_madness" and uids[idx] not in fired_uids
                ),
                -1,
            )
            if m_i < 0:
                next_states.append((w_cur, st_cur, uids, fired_uids))
                continue
            any_fired = True
            new_fired = fired_uids | {uids[m_i]}
            vict_idxs = [idx for idx, o in enumerate(st_cur.jokers) if idx != m_i and not o.eternal]
            if not vict_idxs:
                ns = copy.copy(st_cur)
                jl, cp = list(st_cur.jokers), set()
                mj = _mut_j(jl, cp, m_i)
                mj.ability["x_mult"] = round(float(mj.ability.get("x_mult") or mj.ability.get("Xmult") or 1.0) + 0.5, 4)
                _sync_jokers(jl, cp, ns.joker_slots)
                ns.jokers = jl
                next_states.append((w_cur, ns, uids, new_fired))
            else:
                w_each = w_cur / float(len(vict_idxs))
                for vi in vict_idxs:
                    ns = copy.copy(st_cur)
                    jl, cp = list(st_cur.jokers), set()
                    mj = _mut_j(jl, cp, m_i)
                    mj.ability["x_mult"] = round(
                        float(mj.ability.get("x_mult") or mj.ability.get("Xmult") or 1.0) + 0.5, 4
                    )
                    _apply_joker_passives(ns, jl[vi], -1)
                    kept = [idx for idx in range(len(jl)) if idx != vi]
                    jl = [jl[idx] for idx in kept]
                    new_uids = tuple(uids[idx] for idx in kept)
                    cp = {ni for ni, oi in enumerate(kept) if oi in cp}
                    _sync_jokers(jl, cp, ns.joker_slots)
                    ns.jokers = jl
                    next_states.append((w_each, ns, new_uids, new_fired))
        cur_states = next_states
        if not any_fired:
            break
    return [(w, s) for w, s, _, _ in cur_states]


def expand_madness_remaining_blinds(
    state: GameState,
    steps: Optional[int] = None,
) -> List[Tuple[float, GameState]]:
    """Exact uniform non-Eternal `j_madness` destruction expectation over remaining Small/Big blinds."""
    if steps is None:
        slot = next_blind_info(state)[0]
        eff_steps = 2 if slot == "Small" else (1 if slot == "Big" else 0)
    else:
        eff_steps = max(0, int(steps))
    if eff_steps <= 0 or not any(not j.hidden and not j.debuff and j.key == "j_madness" for j in state.jokers):
        return [(1.0, state)]

    # Fast exact subset enumeration for single Madness (most common case): avoids duplicate orderings.
    mad_idxs = [i for i, j in enumerate(state.jokers) if not j.hidden and not j.debuff and j.key == "j_madness"]
    if len(mad_idxs) == 1:
        m_i = mad_idxs[0]
        vict_idxs = [idx for idx, o in enumerate(state.jokers) if idx != m_i and not o.eternal]
        k_kill = min(eff_steps, len(vict_idxs))
        if k_kill == 0:
            ns = copy.copy(state)
            jl, cp = list(state.jokers), set()
            mj = _mut_j(jl, cp, m_i)
            mj.ability["x_mult"] = round(
                float(mj.ability.get("x_mult") or mj.ability.get("Xmult") or 1.0) + 0.5 * eff_steps, 4
            )
            _sync_jokers(jl, cp, ns.joker_slots)
            ns.jokers = jl
            return [(1.0, ns)]
        combos = list(itertools.combinations(vict_idxs, k_kill))
        w_each = 1.0 / float(len(combos))
        out: List[Tuple[float, GameState]] = []
        for drop_tup in combos:
            drop_set = set(drop_tup)
            ns = copy.copy(state)
            jl, cp = list(state.jokers), set()
            mj = _mut_j(jl, cp, m_i)
            mj.ability["x_mult"] = round(
                float(mj.ability.get("x_mult") or mj.ability.get("Xmult") or 1.0) + 0.5 * eff_steps, 4
            )
            for vi in drop_tup:
                _apply_joker_passives(ns, jl[vi], -1)
            kept = [idx for idx in range(len(jl)) if idx not in drop_set]
            jl = [jl[idx] for idx in kept]
            cp = {ni for ni, oi in enumerate(kept) if oi in cp}
            _sync_jokers(jl, cp, ns.joker_slots)
            ns.jokers = jl
            out.append((w_each, ns))
        return out

    # General multi-Madness fallback: compose exact single-blind triggers.
    branches: List[Tuple[float, GameState]] = [(1.0, state)]
    for _ in range(eff_steps):
        nxt_b: List[Tuple[float, GameState]] = []
        for w, st in branches:
            for w2, st2 in _apply_madness_single_blind(st):
                nxt_b.append((w * w2, st2))
        branches = nxt_b
    return branches


def _finish_single_blind_win_v4(
    st_active: GameState,
    slot: str,
    hands_saved: float,
) -> GameState:
    """Apply round-play scaling, perishable tick, Egg/Gift sell_cost growth, and liquid payout on one branch."""
    s_win = copy.copy(st_active)
    s_win.round = int(st_active.round) + 1
    bc_n = dict(st_active.blind_choices or {})
    if slot == "Small":
        ns = "Big"
        bc_n["Small"] = {**(bc_n.get("Small") if isinstance(bc_n.get("Small"), dict) else {}), "state": "Defeated"}
        bc_n["Big"] = {**(bc_n.get("Big") if isinstance(bc_n.get("Big"), dict) else {}), "state": "Select"}
    elif slot == "Big":
        ns = "Boss"
        bc_n["Big"] = {**(bc_n.get("Big") if isinstance(bc_n.get("Big"), dict) else {}), "state": "Defeated"}
        bc_n["Boss"] = {**(bc_n.get("Boss") if isinstance(bc_n.get("Boss"), dict) else {}), "state": "Select"}
    else:
        ns = "Small"
        s_win.ante = int(st_active.ante) + 1
        s_win.boss_rerolled = False
        if int(st_active.ante) < 8:
            base_amt = _ante_chips(s_win, int(s_win.ante))
            bc_n = {
                "Small": {
                    "state": "Select",
                    "key": "bl_small",
                    "name": "Small Blind",
                    "chips_needed": int(base_amt),
                    "tag_key": None,
                },
                "Big": {
                    "state": "Upcoming",
                    "key": "bl_big",
                    "name": "Big Blind",
                    "chips_needed": int(base_amt * 1.5),
                    "tag_key": None,
                },
                "Boss": {
                    "state": "Upcoming",
                    "key": "",
                    "name": "Boss Blind",
                    "chips_needed": int(base_amt * 2.0),
                    "tag_key": None,
                },
            }
        else:
            bc_n["Boss"] = {**(bc_n.get("Boss") if isinstance(bc_n.get("Boss"), dict) else {}), "state": "Defeated"}

    s_win.blind_choices = bc_n
    s_win.blind_on_deck = ns
    s_win.shop_jokers, s_win.shop_vouchers, s_win.shop_boosters = [], [], []

    bh = effective_base_hands(st_active)
    bd = effective_base_discards(st_active)
    s_win.base_hands = bh
    s_win.base_discards = bd
    h_used = max(1, bh - int(round(max(0.0, float(hands_saved)))))
    ph = infer_primary_hand(st_active)[0]
    n_deck = max(1, len(st_active.full_deck))
    has_burglar = st_active.has_joker("j_burglar")

    # Compute liquid cash payout BEFORE perishable ticks (expected_joker_liquid_cash includes Boss-defeat j_rocket +increase!).
    ox_wipe = ox_wipes_cash_v4(st_active, slot) and int(st_active.money) > 0
    if ox_wipe:
        st_pay = copy.copy(st_active)
        st_pay.money = 0
    else:
        st_pay = st_active
    payout = int(round(expected_liquid_cash_per_round(st_pay, slot=slot, hands_saved=hands_saved)))

    jlist, copied, rem_j = list(st_active.jokers), set(), set()
    h_cp: Optional[Dict[str, Any]] = None
    n_gift = n_holo = n_burnt = 0
    has_start_adder = has_dna = False
    snova = False

    for i, j in enumerate(jlist):
        was_live = not j.debuff and not j.hidden
        if j.perishable and not j.debuff:
            nt = (5 if j.perish_tally is None else int(j.perish_tally)) - 1
            jc = _mut_j(jlist, copied, i)
            jc.perish_tally = max(0, nt)
            jc.debuff = nt <= 0
        if not was_live:
            continue
        k = j.key
        if k in ("j_green_joker", "j_ride_the_bus") or (k == "j_trousers" and ph == "Two Pair"):
            jc = _mut_j(jlist, copied, i)
            delta_m = max(1, h_used - 1) if k == "j_green_joker" else (h_used if k == "j_ride_the_bus" else 2 * h_used)
            jc.ability["mult"] = float(jc.ability.get("mult", 0) or 0) + delta_m
        elif k == "j_square" or (k == "j_runner" and ph == "Straight") or k == "j_wee":
            if k == "j_square":
                dc = 4 * h_used
            elif k == "j_runner":
                dc = 15
            else:
                n2 = sum(1 for c in st_active.full_deck if not c.hidden and not c.is_stone and c.rank_id == 2)
                dc = 8 * round(2 * n2 / n_deck * h_used)
            if dc > 0:
                jc = _mut_j(jlist, copied, i)
                ex = dict(jc.ability.get("extra")) if isinstance(jc.ability.get("extra"), dict) else {}
                ex["chips"] = float(ex.get("chips", 0) or 0) + dc
                jc.ability["extra"] = ex
        elif k == "j_burnt" and bd > 0 and not has_burglar:
            n_burnt += 1
        elif k == "j_egg":
            jc = _mut_j(jlist, copied, i)
            ex = jc.ability.get("extra", 3)
            add_sc = int(ex) if isinstance(ex, (int, float)) and not isinstance(ex, bool) else 3
            jc.sell_cost = int(jc.sell_cost) + max(0, add_sc)
        elif k == "j_gift":
            n_gift += 1
        elif k == "j_rocket" and slot == "Boss":
            jc = _mut_j(jlist, copied, i)
            ex = dict(jc.ability.get("extra")) if isinstance(jc.ability.get("extra"), dict) else {}
            cur_d = float(ex.get("dollars", jc.ability.get("dollars", 1) or 1) or 1)
            inc_d = float(ex.get("increase", 2) or 2)
            ex["dollars"] = cur_d + inc_d
            ex.setdefault("increase", inc_d)
            jc.ability["extra"] = ex
        elif k == "j_campfire" and slot == "Boss":
            jc = _mut_j(jlist, copied, i)
            jc.ability["x_mult"] = 1.0
            if "Xmult" in jc.ability:
                jc.ability["Xmult"] = 1.0
        elif k == "j_hit_the_road":
            jc = _mut_j(jlist, copied, i)
            jc.ability["x_mult"] = 1.0
            if "Xmult" in jc.ability:
                jc.ability["Xmult"] = 1.0
        elif k == "j_invisible":
            jc = _mut_j(jlist, copied, i)
            jc.ability["invis_rounds"] = int(jc.ability.get("invis_rounds", 0) or 0) + 1
        elif k == "j_supernova":
            snova = True
        elif k in ("j_certificate", "j_marble", "j_dna"):
            n_holo += 1
            if k == "j_dna":
                has_dna = True
            else:
                has_start_adder = True
        elif k == "j_popcorn":
            jc = _mut_j(jlist, copied, i)
            nm = float(jc.ability.get("mult", 20) or 20) - 4.0
            if nm <= 0:
                rem_j.add(i)
            else:
                jc.ability["mult"] = nm
        elif k == "j_ice_cream":
            jc = _mut_j(jlist, copied, i)
            ex = dict(jc.ability.get("extra")) if isinstance(jc.ability.get("extra"), dict) else {}
            nc = float(ex.get("chips", 100) or 100) - 5.0 * h_used
            if nc <= 0:
                rem_j.add(i)
            else:
                ex["chips"] = nc
                jc.ability["extra"] = ex
        elif k == "j_turtle_bean":
            jc = _mut_j(jlist, copied, i)
            ex = dict(jc.ability.get("extra")) if isinstance(jc.ability.get("extra"), dict) else {}
            chs = int(jc.ability.get("h_size", ex.get("h_size", 5)) or 5)
            hmod = int(ex.get("h_mod", 1) or 1)
            nh = chs - hmod
            s_win.hand_size = max(1, int(s_win.hand_size) - min(chs, hmod))
            if nh <= 0:
                rem_j.add(i)
            else:
                jc.ability["h_size"] = nh
                jc.ability["extra"] = {"h_size": nh, "h_mod": hmod}
        elif k in ("j_selzer", "j_seltzer"):
            jc = _mut_j(jlist, copied, i)
            raw_ex = jc.ability.get("extra", 10)
            cur_sz = int(raw_ex.get("hands", 10) if isinstance(raw_ex, dict) else (raw_ex or 10))
            nx = cur_sz - h_used
            if nx <= 0:
                rem_j.add(i)
            elif isinstance(raw_ex, dict):
                jc.ability["extra"] = {**raw_ex, "hands": nx}
            else:
                jc.ability["extra"] = nx

    # Gift Card adds +1 sell_cost to ALL owned jokers (including debuffed/perished!) and consumables (preserving Observatory Planets).
    if n_gift > 0:
        for i in range(len(jlist)):
            _mut_j(jlist, copied, i).sell_cost += n_gift
        if s_win.consumables:
            s_win.consumables = [copy.copy(c) for c in s_win.consumables]
            for c in s_win.consumables:
                c.sell_cost = int(c.sell_cost) + n_gift

    any_hid_j = any(o.hidden for o in st_active.jokers)
    n_cp_act = (
        0
        if any_hid_j
        else sum(1 for o in st_active.jokers if not o.hidden and not o.debuff and o.key in ("j_blueprint", "j_brainstorm"))
    )
    if n_burnt > 0:
        b_tot = _count_live_key_with_copiers(st_active.jokers, "j_burnt") if any_hid_j else (n_burnt + n_cp_act)
        h_cp = dict(s_win.hands) if h_cp is None else h_cp
        _level_hand_cow(h_cp, ph, b_tot)
    if has_start_adder:
        if any_hid_j:
            n_holo += sum(
                1
                for o in st_active.jokers
                if not o.hidden
                and not o.debuff
                and o.key in ("j_blueprint", "j_brainstorm")
                and (tgt := _resolve_copier_target(o, st_active.jokers)) is not None
                and not tgt.hidden
                and not tgt.debuff
                and tgt.key in ("j_certificate", "j_marble")
            )
        else:
            n_holo += n_cp_act
    if has_dna:
        n_holo += (
            _count_live_key_with_copiers(st_active.jokers, "j_dna") - sum(1 for o in st_active.jokers if not o.hidden and not o.debuff and o.key == "j_dna")
            if any_hid_j
            else n_cp_act
        )
    if n_holo > 0:
        _scale_joker(jlist, copied, "j_hologram", "x_mult", 0.25 * n_holo, 1.0)
    if snova and ph in (h_cp if h_cp is not None else s_win.hands):
        h_cp = dict(s_win.hands) if h_cp is None else h_cp
        hp = copy.copy(h_cp[ph])
        hp.played = int(hp.played) + h_used
        h_cp[ph] = hp
    if h_cp is not None:
        s_win.hands = h_cp

    if rem_j:
        s_win.joker_slots = max(0, int(s_win.joker_slots) - sum(1 for i in rem_j if jlist[i].edition == "negative"))
        kept = [i for i in range(len(jlist)) if i not in rem_j]
        jlist = [jlist[i] for i in kept]
        copied = {ni for ni, oi in enumerate(kept) if oi in copied}

    _sync_jokers(jlist, copied, s_win.joker_slots)
    s_win.jokers = jlist
    s_win.money = payout if ox_wipe else (int(st_active.money) + payout)
    s_win.reroll_cost = (
        0
        if "tag_d_six" in st_active.tags
        else max(1, 5 - 2 * st_active.has_voucher("v_reroll_surplus") - 2 * st_active.has_voucher("v_reroll_glut"))
    )
    s_win.free_rerolls = sum(1 for j in s_win.jokers if not j.debuff and not j.hidden and j.key == "j_chaos")
    return s_win


def blind_win_blue_seal_branch_v4(state: GameState, s_win: GameState) -> Optional[Tuple[float, GameState]]:
    """V4 Blue Seal branch: preserves `v_observatory` held primary-hand Planet `1.5x` value instead of consuming it."""
    n_blue = sum(1 for c in state.full_deck if not c.hidden and not c.debuff and c.seal == "Blue")
    if n_blue <= 0 or not state.full_deck or len(s_win.consumables) >= int(s_win.consumable_slots):
        return None
    p_bs = _hypergeom_hit(len(state.full_deck), n_blue, _round_cards_seen(state))
    if p_bs <= 1e-9:
        return None
    s_bs = copy.copy(s_win)
    ph = infer_primary_hand(s_win)[0]
    n_mime = _count_live_key_invariant(s_win.jokers, "j_mime")
    free_c = max(0, int(s_win.consumable_slots) - len(s_win.consumables))
    lv_add = min(1 + n_mime, free_c)
    if lv_add <= 0:
        return None
    if s_bs.has_voucher("v_observatory"):
        # Hold primary-hand Planet(s) in consumables for 1.5x^k Observatory Mult!
        pl_key = HAND_TO_PLANET.get(ph, "c_mercury")
        cl = list(s_bs.consumables)
        for _ in range(lv_add):
            cc = _make_cons_card(pl_key)
            cc.index = len(cl) + 1
            cl.append(cc)
        s_bs.consumables = cl
        return (p_bs, s_bs)

    h_cp, jl, cp = dict(s_bs.hands), list(s_bs.jokers), set()
    _level_hand_cow(h_cp, ph, lv_add)
    _scale_joker(jl, cp, "j_constellation", "x_mult", 0.1 * lv_add, 1.0)
    s_bs.hands, s_bs.jokers = h_cp, jl
    return (p_bs, s_bs)


def _apply_blind_start_triggers(state: GameState, slot: str) -> List[Tuple[float, GameState]]:
    """Apply left-to-right `j_ceremonial` Dagger & `j_madness` (Small/Big only) using immutable slot UIDs."""
    has_dag = any(not j.hidden and not j.debuff and j.key == "j_ceremonial" for j in state.jokers)
    has_mad = slot != "Boss" and any(not j.hidden and not j.debuff and j.key == "j_madness" for j in state.jokers)
    if not has_dag and not has_mad:
        return [(1.0, state)]

    init_uids = tuple(range(len(state.jokers)))
    cur_states: List[Tuple[float, GameState, Tuple[int, ...], frozenset[int]]] = [
        (1.0, state, init_uids, frozenset())
    ]
    for _ in range(len(state.jokers)):
        next_states: List[Tuple[float, GameState, Tuple[int, ...], frozenset[int]]] = []
        any_fired = False
        for w_cur, st_cur, uids, fired_uids in cur_states:
            t_idx = next(
                (
                    idx
                    for idx, j in enumerate(st_cur.jokers)
                    if not j.hidden
                    and not j.debuff
                    and uids[idx] not in fired_uids
                    and (j.key == "j_ceremonial" or (slot != "Boss" and j.key == "j_madness"))
                ),
                -1,
            )
            if t_idx < 0:
                next_states.append((w_cur, st_cur, uids, fired_uids))
                continue
            any_fired = True
            trig = st_cur.jokers[t_idx]
            new_fired = fired_uids | {uids[t_idx]}
            if trig.key == "j_ceremonial":
                if t_idx + 1 < len(st_cur.jokers) and not st_cur.jokers[t_idx + 1].eternal:
                    ns = copy.copy(st_cur)
                    jl, cp = list(st_cur.jokers), set()
                    jc = _mut_j(jl, cp, t_idx)
                    vict = jl[t_idx + 1]
                    jc.ability["mult"] = float(jc.ability.get("mult", 0.0) or 0.0) + 2.0 * max(0.0, float(vict.sell_cost))
                    _apply_joker_passives(ns, vict, -1)
                    kept = [idx for idx in range(len(jl)) if idx != t_idx + 1]
                    jl = [jl[idx] for idx in kept]
                    new_uids = tuple(uids[idx] for idx in kept)
                    cp = {ni for ni, oi in enumerate(kept) if oi in cp}
                    _sync_jokers(jl, cp, ns.joker_slots)
                    ns.jokers = jl
                    next_states.append((w_cur, ns, new_uids, new_fired))
                else:
                    next_states.append((w_cur, st_cur, uids, new_fired))
            else:
                # j_madness on Small/Big blind: +0.5x and exact uniform non-Eternal destruction!
                vict_idxs = [idx for idx, o in enumerate(st_cur.jokers) if idx != t_idx and not o.eternal]
                if not vict_idxs:
                    ns = copy.copy(st_cur)
                    jl, cp = list(st_cur.jokers), set()
                    mj = _mut_j(jl, cp, t_idx)
                    mj.ability["x_mult"] = round(
                        float(mj.ability.get("x_mult") or mj.ability.get("Xmult") or 1.0) + 0.5, 4
                    )
                    _sync_jokers(jl, cp, ns.joker_slots)
                    ns.jokers = jl
                    next_states.append((w_cur, ns, uids, new_fired))
                else:
                    w_each = w_cur / float(len(vict_idxs))
                    for vi in vict_idxs:
                        ns = copy.copy(st_cur)
                        jl, cp = list(st_cur.jokers), set()
                        mj = _mut_j(jl, cp, t_idx)
                        mj.ability["x_mult"] = round(
                            float(mj.ability.get("x_mult") or mj.ability.get("Xmult") or 1.0) + 0.5, 4
                        )
                        _apply_joker_passives(ns, jl[vi], -1)
                        kept = [idx for idx in range(len(jl)) if idx != vi]
                        jl = [jl[idx] for idx in kept]
                        new_uids = tuple(uids[idx] for idx in kept)
                        cp = {ni for ni, oi in enumerate(kept) if oi in cp}
                        _sync_jokers(jl, cp, ns.joker_slots)
                        ns.jokers = jl
                        next_states.append((w_each, ns, new_uids, new_fired))
        cur_states = next_states
        if not any_fired:
            break
    return [(w, s) for w, s, _, _ in cur_states]


def apply_blind_win_transition_v4(
    state: GameState,
    slot: Optional[str] = None,
    hands_saved: float = 0.0,
    *,
    include_blue_seal: bool = False,
) -> List[Tuple[float, GameState]]:
    """V4 pure-physics blind-win transition returning exact `(weight, next_state)` branches.

    Fixes:
      1. True liquid cash payout via `expected_liquid_cash_per_round` (zero Egg/Gift double counting).
      2. `j_ceremonial` Dagger `+2 * sell_cost` sacrifice when non-Eternal fodder sits to its right.
      3. Exact uniform non-Eternal `j_madness` destruction on Small/Big blinds (never Boss).
      4. Preserves all perished jokers' `sell_cost` for `temperance_payout_v4` & Gift Card growth.
      5. Preserves true `0` `base_discards` after `v_petroglyph` (prevents false Burnt/Delayed Grat triggers).
      6. Preserves `v_observatory` held primary-hand Planet `1.5x` value (including Blue Seal spawns).
    """
    eff_slot = slot if slot in ("Small", "Big", "Boss") else next_blind_info(state)[0]

    # Exact left-to-right blind-start triggers: Ceremonial Dagger (all blinds) & Madness (Small/Big only).
    start_branches = _apply_blind_start_triggers(state, eff_slot)

    out: List[Tuple[float, GameState]] = []
    for w_b, st_b in start_branches:
        s_win = _finish_single_blind_win_v4(st_b, eff_slot, hands_saved)
        if include_blue_seal:
            bs = blind_win_blue_seal_branch_v4(st_b, s_win)
            if bs is not None:
                p_bs, s_bs = bs
                if p_bs < 1.0 - 1e-9:
                    out.append((w_b * (1.0 - p_bs), s_win))
                out.append((w_b * p_bs, s_bs))
                continue
        out.append((w_b, s_win))
    return out


def apply_luchador_sell_v4(state: GameState, luch_idx: int) -> Optional[GameState]:
    """Exact Balatro 1.0.1o Luchador sell physics on an active Boss Blind (zero cash clamping)."""
    if not (0 <= luch_idx < len(state.jokers)):
        return None
    tgt = state.jokers[luch_idx]
    if tgt.key != "j_luchador" or tgt.debuff or tgt.eternal or not tgt.can_sell:
        return None
    if state.state_name != "SELECTING_HAND" or not (state.blind.boss and not state.blind.disabled):
        return None

    nxt = copy.copy(state)
    # Exact cash update with NO max(0, ...) clamp (preserves Credit Card negative cash & bankrupt_at = -20!).
    nxt.money = int(state.money) + int(tgt.sell_cost)
    jlist = [j for i, j in enumerate(state.jokers) if i != luch_idx]
    copied: set[int] = set()

    # Removes Negative joker_slots bonus if Luchador was Negative.
    _apply_joker_passives(nxt, tgt, -1)

    bcp = copy.copy(state.blind)
    bcp.disabled = True
    bcp.only_hand = None
    bkey = bcp.key

    # Un-hide Amber Acorn & un-debuff Crimson Heart BEFORE checking live Burglar / Campfire / Credit Card.
    for ji, j in enumerate(jlist):
        per_dead = bool(j.perishable and j.perish_tally is not None and int(j.perish_tally) <= 0)
        need_unhide = bool(j.hidden)
        need_undeb = bool(bkey == "bl_final_heart" and j.debuff and not per_dead)
        if need_unhide or need_undeb:
            jc = _mut_j(jlist, copied, ji)
            if need_unhide:
                jc.hidden = False
            if need_undeb:
                jc.debuff = False

    # Resync bankrupt_at after un-debuffing Crimson Heart jokers (restores Credit Card -$20 per live copy).
    nxt.bankrupt_at = -20 * sum(1 for j in jlist if not j.hidden and not j.debuff and j.key == "j_credit_card")

    if bkey in ("bl_wall", "bl_final_vessel"):
        bcp.chips_needed = int(_ante_chips(state, int(state.ante)) * 2)
    elif bkey == "bl_needle":
        nxt_tmp = copy.copy(nxt)
        nxt_tmp.jokers = jlist
        bh = effective_base_hands(nxt_tmp) + 3 * _count_live_key_with_copiers(jlist, "j_burglar")
        nxt.hands_left = max(int(nxt.hands_left), max(1, bh - int(nxt.hands_played or 0)))
    elif bkey == "bl_water":
        if _count_live_key_with_copiers(jlist, "j_burglar") == 0:
            nxt_tmp = copy.copy(nxt)
            nxt_tmp.jokers = jlist
            bd = effective_base_discards(nxt_tmp)
            nxt.discards_left = max(int(nxt.discards_left), max(0, bd - int(nxt.discards_used or 0)))
    elif bkey == "bl_manacle":
        nxt.hand_size = int(nxt.hand_size or 8) + 1

    # Un-debuff / un-hide / clear forced_selection on hand, full_deck, and remaining_deck.
    if nxt.hand and any(c.debuff or c.hidden or c.forced_selection for c in nxt.hand):
        nh: List[PlayingCard] = []
        for c in nxt.hand:
            if c.debuff or c.hidden or c.forced_selection:
                cc = copy.copy(c)
                cc.debuff = False
                cc.hidden = False
                cc.forced_selection = False
                nh.append(cc)
            else:
                nh.append(c)
        nxt.hand = nh

    for attr in ("full_deck", "remaining_deck"):
        dk = getattr(nxt, attr)
        if dk and any(c.debuff or c.forced_selection for c in dk):
            nd = []
            for c in dk:
                if c.debuff or c.forced_selection:
                    cc = copy.copy(c)
                    cc.debuff = False
                    cc.forced_selection = False
                    nd.append(cc)
                else:
                    nd.append(c)
            setattr(nxt, attr, nd)

    nxt.blind = bcp
    _scale_joker(jlist, copied, "j_campfire", "x_mult", 0.25, 1.0)
    _sync_jokers(jlist, copied, nxt.joker_slots)
    nxt.jokers = jlist
    return nxt
