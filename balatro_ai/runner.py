"""Main AI runner, live differential scorer verifier, benchmark, and streak mode."""
from __future__ import annotations

import argparse
import copy
import json
import os
import re
import sys
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

from balatro_ai.client import BalatroClient, BridgeError
from balatro_ai.engine.cards import GameState
from balatro_ai.engine.scorer import score_hand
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
    _effective_boss_target,
    _find_luchador_sell_index,
    _find_plant_pareidolia_sell_index,
    _next_blind_target,
    _weakest_sellable_joker,
    choose_ante8_boss_shop_override,
    choose_verdant_leaf_sell,
    estimate_build_power,
    estimate_build_power_for_jokers,
    evaluate_joker_value,
    project_ante8_power,
    score_lineup_for_shop,
    solve_blind_select,
    solve_shop,
)


class _TeeStream:
    """Duplicate stream writes to an open UTF-8 log file with immediate flush."""

    def __init__(self, orig: Any, log_fh: Any) -> None:
        self._orig = orig
        self._log_fh = log_fh
        self.encoding = getattr(orig, "encoding", "utf-8")

    def write(self, data: str) -> int:
        res = self._orig.write(data)
        self._orig.flush()
        self._log_fh.write(data)
        self._log_fh.flush()
        return res

    def flush(self) -> None:
        self._orig.flush()
        self._log_fh.flush()

    def isatty(self) -> bool:
        return bool(getattr(self._orig, "isatty", lambda: False)())


LOG_PATH = Path(__file__).resolve().parent / "logs" / "runs.jsonl"
TRACE_DIR = Path(__file__).resolve().parent / "logs" / "traces"


def _log_run(record: Dict[str, Any]) -> None:
    LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
    with LOG_PATH.open("a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")


def _fmt_stickers(obj: Any) -> str:
    parts = [
        getattr(obj, "edition", None) or "",
        "E" if getattr(obj, "eternal", False) else "",
        "P" if getattr(obj, "perishable", False) else "",
        "R" if getattr(obj, "rental", False) else "",
    ]
    return "|".join(p for p in parts if p)


def _fmt_dict_stickers(d: Dict[str, Any]) -> str:
    parts = [
        str(d.get("edition") or ""),
        "E" if d.get("eternal") else "",
        "P" if d.get("perishable") else "",
        "R" if d.get("rental") else "",
    ]
    return "|".join(p for p in parts if p)


def _trace_shop_snapshot(st: GameState) -> str:
    try:
        from balatro_ai.solver.shop_solver import _best_joker_delta_u, _item_to_joker_card, _weakest_sellable_joker, evaluate_state_utility

        pwr, _, _ = score_lineup_for_shop(st, st.jokers)
        p8 = project_ante8_power(st, st.jokers)
        _, next_t = _next_blind_target(st)
        boss_t = _effective_boss_target(st)
        u_now_fast = evaluate_state_utility(st, n_samples=2)
        weak_v = _weakest_sellable_joker(st, n_samples=2) if len(st.jokers) >= st.joker_slots else None
        owned = [
            f"{j.key}({'|'.join(p for p in (_fmt_stickers(j), '!sell' if (not j.eternal and not j.can_sell) else '') if p)})"
            if (_fmt_stickers(j) or (not j.eternal and not j.can_sell))
            else j.key
            for j in st.jokers
        ]
        offers = []
        for it in st.shop_jokers:
            if it.set == "Joker":
                st_str = _fmt_stickers(it)
                jc = _item_to_joker_card(it)
                jv = (_best_joker_delta_u(jc, st, price=it.cost, u_now_cached=u_now_fast, fast_single_victim=weak_v, n_samples=2) * 140.0) if jc is not None else -50.0
                offers.append(f"({it.key}, ${it.cost}, '{st_str}', jv={jv:.1f})")
            else:
                offers.append(f"({it.key or it.name}, ${it.cost}, '{it.set}')")
        boosters = [(b.name, f"${b.cost}") for b in st.shop_boosters]
        vouchers = [(v.key, f"${v.cost}") for v in st.shop_vouchers]
        return (
            f"[A{st.ante} R{st.round} SHOP] ${st.money} pwr={pwr:.0f}/{next_t:.0f} boss={boss_t:.0f} p8={p8:.0f} "
            f"| Owned={owned} | OfferJokers={offers} | Boosters={boosters} | Vouchers={vouchers}"
        )
    except Exception as exc:
        return f"[A{st.ante} R{st.round} SHOP] ${st.money} (trace err: {exc})"


def _write_loss_trace(
    st: GameState,
    deck: str,
    stake: int,
    peak_money: int,
    trace: List[str],
) -> Path:
    TRACE_DIR.mkdir(parents=True, exist_ok=True)
    ts = time.strftime("%Y%m%d_%H%M%S")
    blind_slug = re.sub(r"[^A-Za-z0-9]+", "_", (st.blind.name or "Unknown")).strip("_")
    stem = f"loss_{ts}_{deck}_s{stake}_A{st.ante}_R{st.round}_{blind_slug}"
    path = TRACE_DIR / f"{stem}.log"
    dup_idx = 2
    while path.exists():
        path = TRACE_DIR / f"{stem}_{dup_idx}.log"
        dup_idx += 1
    try:
        hand_lvs = {
            h: (f"Lv{st.hands[h].level}(x{st.hands[h].played})" if h in st.hands else "-")
            for h in ("Pair", "High Card", "Two Pair", "Flush", "Straight")
        }
        blue_seals = sum(1 for c in st.full_deck if c.seal == "Blue")
        steel_cnt = sum(1 for c in st.full_deck if c.is_steel)
        glass_cnt = sum(1 for c in st.full_deck if c.is_glass)
        joker_lines = []
        for j in st.jokers:
            ab = j.ability if isinstance(j.ability, dict) else {}
            ex = ab.get("extra") if isinstance(ab.get("extra"), dict) else {}
            stats = {
                k: v for k, v in (
                    ("mult", ab.get("mult") or ab.get("t_mult") or ex.get("mult")),
                    ("chips", ab.get("t_chips") or ex.get("chips")),
                    ("x_mult", ab.get("x_mult") or ab.get("Xmult") or ex.get("x_mult")),
                )
                if v not in (None, 0, 0.0, 1, 1.0)
            }
            joker_lines.append(f"  - {j.key} ({j.name}) [{_fmt_stickers(j) or 'clean'}] {stats}")
        header = [
            f"=== LOSS TRACE: {deck} Stake {stake} ===",
            f"Death: Ante {st.ante} Round {st.round} | {st.blind.name} | chips={int(st.chips)}/{st.blind.chips_needed}",
            f"Economy: final=${st.money} | peak=${peak_money}",
            f"Hands: {hand_lvs}",
            f"Deck: size={len(st.full_deck)} blue_seals={blue_seals} steel={steel_cnt} glass={glass_cnt}",
            "Final Jokers:",
            *(joker_lines or ["  (none)"]),
            "",
            "--- Chronological Trace ---",
        ]
        path.write_text("\n".join(header + trace) + "\n", encoding="utf-8")
    except Exception as exc:
        path.write_text(f"TRACE FORMAT ERROR: {exc}\n" + "\n".join(trace) + "\n", encoding="utf-8")
    return path


def _maybe_reorder_utility(client: BalatroClient, state: GameState, target_keys: List[str]) -> None:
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
    # Keep Ceremonial Dagger rightmost so it doesn't destroy a keeper Joker (even after utility reordering)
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


def _item_fail_key(obj: Any) -> Tuple[int, str]:
    return (int(getattr(obj, "sort_id", 0) or 0), str(getattr(obj, "key", "") or ""))


def _mask_shop_failures(
    state: GameState,
    failed_cons: set[Tuple[int, str]],
    failed_buy_use: set[Tuple[int, str]],
    failed_cons_sell: Optional[set[Tuple[int, str]]] = None,
) -> GameState:
    if not failed_cons and not failed_buy_use and not failed_cons_sell:
        return state
    st_s = copy.copy(state)
    if (failed_cons or failed_cons_sell) and state.consumables:
        masked_c = []
        for pos, c in enumerate(state.consumables, start=1):
            fk = _item_fail_key(c)
            if failed_cons_sell and fk in failed_cons_sell:
                continue
            c_c = copy.copy(c)
            if not c_c.index:
                c_c.index = pos
            if fk in failed_cons:
                c_c.can_use = False
                c_c.min_highlighted = 99
                c_c.max_highlighted = 99
            masked_c.append(c_c)
        st_s.consumables = masked_c
    if failed_buy_use and state.shop_jokers:
        kept = []
        for pos, it in enumerate(state.shop_jokers, start=1):
            if _item_fail_key(it) in failed_buy_use:
                continue
            it_c = copy.copy(it)
            if not it_c.index:
                it_c.index = pos
            kept.append(it_c)
        st_s.shop_jokers = kept
    return st_s


def _mask_aux_failures(
    state: GameState,
    failed_cons: set[Tuple[int, str]],
    failed_cons_sell: set[Tuple[int, str]],
    failed_joker_sell: set[Tuple[int, str]],
    failed_reroll: bool = False,
) -> GameState:
    if not failed_cons and not failed_cons_sell and not failed_joker_sell and not failed_reroll:
        return state
    st_s = copy.copy(state)
    if (failed_cons or failed_cons_sell) and state.consumables:
        masked_c = []
        for pos, c in enumerate(state.consumables, start=1):
            fk = _item_fail_key(c)
            if fk in failed_cons_sell:
                continue
            c_c = copy.copy(c)
            if not c_c.index:
                c_c.index = pos
            if fk in failed_cons:
                c_c.can_use = False
                c_c.min_highlighted = 99
                c_c.max_highlighted = 99
            masked_c.append(c_c)
        st_s.consumables = masked_c
    if failed_joker_sell and state.jokers:
        masked_j = []
        for pos, j in enumerate(state.jokers, start=1):
            j_c = copy.copy(j)
            if not j_c.index:
                j_c.index = pos
            if _item_fail_key(j) in failed_joker_sell:
                j_c.can_sell = False
            masked_j.append(j_c)
        st_s.jokers = masked_j
    if failed_reroll:
        st_s.boss_rerolled = True
        st_s.vouchers = [v for v in state.vouchers if v != "v_retcon"]
    return st_s


def _should_sell_luchador(state: GameState) -> bool:
    return _find_luchador_sell_index(state) is not None


def _handle_verdant_leaf(client: BalatroClient, state: GameState) -> Optional[GameState]:
    idx = choose_verdant_leaf_sell(state)
    return client.sell_joker(idx) if idx is not None else None


def verify_scorer_live(client: BalatroClient, target_hands: int = 30) -> int:
    """Play live hands and compare scorer.py exact prediction vs Balatro.exe actual chips."""
    client.switch_profile(profile=3, name="AI_BOT", unlock_all=True)
    client.set_speed("turbo")
    st = client.start_run(deck="b_checkered", stake=8)
    checked = 0
    mismatches = 0

    while checked < target_hands:
        if st.game_over or st.state_name == "GAME_OVER" or st.won:
            if st.won and not st.game_over and st.state_name != "GAME_OVER":
                client.dismiss_win()
            st = client.start_run(deck="b_checkered", stake=8)
            continue

        if st.state_name == "BLIND_SELECT":
            st = client.select_blind()
        elif st.state_name == "SELECTING_HAND":
            dec = solve_hand(st)
            if dec.action == "discard":
                st = client.discard(dec.card_indices, dec.joker_order)
                continue
            played_cards = [st.hand[i - 1] for i in dec.card_indices]
            played_set = set(dec.card_indices)
            held_cards = [c for c in st.hand if c.index not in played_set]
            j_ordered = [st.jokers[i - 1] for i in dec.joker_order] if dec.joker_order else st.jokers
            pred = score_hand(st, played_cards, held_cards, j_ordered)
            chips_before = st.chips
            blind_name = st.blind.name
            st_after = client.play(dec.card_indices, dec.joker_order)
            if st_after.state_name == "SELECTING_HAND":
                actual_delta = int(round(st_after.chips - chips_before))
                is_det = (
                    pred.min_score == pred.max_score
                    and not any(c.hidden for c in played_cards + held_cards)
                    and not any(j.hidden for j in j_ordered)
                )
                if is_det:
                    checked += 1
                    ok = (actual_delta == pred.min_score)
                    if not ok:
                        mismatches += 1
                    print(
                        f"[{checked:2d}/{target_hands}] {blind_name} | {pred.hand_name:14s} | "
                        f"pred={pred.min_score} actual={actual_delta} {'OK' if ok else 'MISMATCH!'}"
                    )
            st = st_after
        elif st.state_name == "ROUND_EVAL":
            st = client.cash_out()
        elif st.state_name == "SHOP":
            sdec = solve_shop(st)
            if sdec.action == "buy_joker":
                st = client.buy_card(sdec.area, sdec.index, buy_and_use=False)
            elif sdec.action == "buy_and_use":
                st = client.buy_card(sdec.area, sdec.index, buy_and_use=True)
            elif sdec.action == "buy_voucher":
                st = client.buy_card(sdec.area, sdec.index)
            elif sdec.action == "buy_booster":
                st = client.buy_card(sdec.area, sdec.index)
            elif sdec.action == "sell_joker":
                st = client.sell_joker(sdec.index)
            elif sdec.action == "reroll":
                st = client.reroll_shop()
            else:
                st = client.next_round()
        elif "PACK" in st.state_name or "BOOSTER" in st.state_name:
            pdec = solve_pack(st)
            if pdec.action == "sell_joker":
                st = client.sell_joker(pdec.index)
            elif pdec.action == "pack_select":
                st = client.pack_select(pdec.index, pdec.targets)
            else:
                st = client.pack_skip()
        else:
            time.sleep(0.1)
            st = client.get_state()

    print(f"Differential check complete: {checked} deterministic hands, {mismatches} mismatches.")
    return mismatches


def _p99_ms(vals: List[float]) -> float:
    if not vals:
        return 0.0
    s = sorted(vals)
    pos = 0.99 * (len(s) - 1)
    lo = int(pos)
    hi = min(len(s) - 1, lo + 1)
    return s[lo] + (pos - lo) * (s[hi] - s[lo])


def run_one_game(
    client: BalatroClient,
    deck: str,
    stake: int = 8,
    speed_mode: str = "turbo",
    verbose: bool = True,
    seed: Optional[str] = None,
    shop_policy: Optional[Any] = None,
    solver: str = "v1",
    value_model: Optional[Any] = None,
    solver_ctx: Optional[Any] = None,
    mcts_sims: int = 96,
    mcts_m_root: int = 10,
    mcts_depth: int = 6,
    mcts_chance_draws: int = 12,
    pol_weight: float = 0.015,
    q_temp: float = 0.015,
    q_weight: float = 0.25,
    v_shop_leaf_weight: float = 0.50,
) -> Dict[str, Any]:
    """Execute one complete unseeded Balatro run from Ante 1 to Win or Game Over."""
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
            n_sim = 10 if os.environ.get("BALATRO_AI_FAST_SIM") == "1" else 16
            vm = value_model if value_model is not None else BootstrapValueV0()
            v2_ctx = v2_search_mod.V2SolverContext(model=vm, n_sim_samples=n_sim)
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
            n_sim = 10 if os.environ.get("BALATRO_AI_FAST_SIM") == "1" else 16
            v2_ctx = v2_search_mod.V3SolverContext(
                model=vm,
                n_sim_samples=n_sim,
                eval_mode=True,
                num_simulations=int(mcts_sims),
                m_root=int(mcts_m_root),
                max_depth=int(mcts_depth),
                chance_draws=int(mcts_chance_draws),
                pol_weight=float(pol_weight),
                q_temp=float(q_temp),
            )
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
            vm = value_model
            if isinstance(vm, str) and ("," in vm or "@" in vm):
                from balatro_ai.solver_v4.gpu_server_v4 import CPULiveV4Ensemble

                vm = CPULiveV4Ensemble.from_spec(vm, device="cpu")
            elif isinstance(vm, (str, os.PathLike)):
                from balatro_ai.solver_v4.net_v4 import load_v4_model

                vm, _ = load_v4_model(vm, device="cpu")
            elif vm is None:
                vm = BootstrapValueV0()
            fast = os.environ.get("BALATRO_AI_FAST_SIM") == "1"
            v2_ctx = v2_search_mod.V4SolverContext(
                model=vm,
                n_sim_samples=10 if fast else 16,
                booster_draws=12 if fast else 16,
                reroll_draws=12 if fast else 20,
                eval_mode=True,
                q_weight=float(q_weight),
                pol_weight=float(pol_weight),
                v_shop_leaf_weight=float(v_shop_leaf_weight),
                q_temp=float(q_temp),
            )

    t0 = time.time()
    client.set_speed(speed_mode)
    st = client.start_run(deck=deck, stake=stake, seed=seed)
    last_good = st
    shop_steps = 0
    policy_shop_actions = 0
    blind_steps = 0
    pack_steps = 0
    hands_played_total = 0
    discards_total = 0
    peak_money = st.money
    trace: List[str] = []
    shop_ms: List[float] = []
    shop_snap_logged = False
    pending_swap_buy: Optional[Tuple[int, str, bool]] = None
    shop_bought_keys: set[str] = set()
    shop_failed_cons: set[Tuple[int, str]] = set()
    shop_failed_cons_sell: set[Tuple[int, str]] = set()
    shop_failed_buy_use: set[Tuple[int, str]] = set()
    blind_failed_cons: set[Tuple[int, str]] = set()
    blind_failed_cons_sell: set[Tuple[int, str]] = set()
    blind_failed_joker_sell: set[Tuple[int, str]] = set()
    blind_failed_reroll = False
    pack_failed_cons: set[Tuple[int, str]] = set()
    pack_failed_cons_sell: set[Tuple[int, str]] = set()
    pack_failed_joker_sell: set[Tuple[int, str]] = set()
    known_jokers_cache: List[Any] = []
    acorn_assignments_cache: List[Any] = []
    step_guard = 0

    try:
        while step_guard < 1500:
            step_guard += 1
            peak_money = max(peak_money, st.money)
            if st.jokers and not any(j.hidden for j in st.jokers):
                import copy as _copy
                known_jokers_cache = [_copy.copy(j) for j in st.jokers]
                acorn_assignments_cache = []
            elif st.jokers and any(j.hidden for j in st.jokers) and known_jokers_cache:
                st.known_jokers = known_jokers_cache
                if not acorn_assignments_cache or len(acorn_assignments_cache[0]) != len(st.jokers):
                    acorn_assignments_cache = init_acorn_assignments(st.jokers, known_jokers_cache)
                st.acorn_assignments = acorn_assignments_cache
            if st.game_over or st.state_name == "GAME_OVER":
                import copy
                elapsed = round(time.time() - t0, 2)
                death_st = copy.copy(last_good)
                death_st.chips = max(float(last_good.chips), float(st.chips))
                trace_path = _write_loss_trace(death_st, deck, stake, peak_money, trace)
                rec = {
                    "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S"),
                    "won": False,
                    "deck": deck,
                    "stake": stake,
                    "seeded": death_st.seeded,
                    "ante": death_st.ante,
                    "round": death_st.round,
                    "death_blind": death_st.blind.name,
                    "death_chips": death_st.chips,
                    "death_needed": death_st.blind.chips_needed,
                    "money": death_st.money,
                    "jokers": [f"{j.key}({j.edition or ''}{'|E' if j.eternal else ''}{'|P' if j.perishable else ''}{'|R' if j.rental else ''})" for j in death_st.jokers],
                    "hands_played": hands_played_total,
                    "discards_used": discards_total,
                    "elapsed_s": elapsed,
                    "shop_ms": shop_ms,
                    "mean_shop_ms": round(sum(shop_ms) / len(shop_ms), 2) if shop_ms else 0.0,
                    "p99_shop_ms": round(_p99_ms(shop_ms), 2),
                    "trace_path": str(trace_path),
                    **({"seed": seed} if seed else {}),
                }
                if verbose:
                    print(
                        f"[LOSS] {deck} Ante {death_st.ante} ({death_st.blind.name} "
                        f"{int(death_st.chips)}/{death_st.blind.chips_needed}) | ${death_st.money} | "
                        f"Jokers={[j.name for j in death_st.jokers]}"
                    )
                    print(f"[TRACE] {trace_path}")
                return rec

            if st.won:
                elapsed = round(time.time() - t0, 2)
                win_jokers = (
                    known_jokers_cache
                    if (any(j.hidden or not j.key for j in st.jokers) and len(known_jokers_cache) == len(st.jokers))
                    else st.jokers
                )
                rec = {
                    "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S"),
                    "won": True,
                    "deck": deck,
                    "stake": stake,
                    "seeded": st.seeded,
                    "ante": st.ante,
                    "round": st.round,
                    "money": st.money,
                    "jokers": [f"{j.key}({j.edition or ''}{'|E' if j.eternal else ''}{'|P' if j.perishable else ''}{'|R' if j.rental else ''})" for j in win_jokers],
                    "hands_played": hands_played_total,
                    "discards_used": discards_total,
                    "elapsed_s": elapsed,
                    "shop_ms": shop_ms,
                    "mean_shop_ms": round(sum(shop_ms) / len(shop_ms), 2) if shop_ms else 0.0,
                    "p99_shop_ms": round(_p99_ms(shop_ms), 2),
                    "profile_streak": st.profile_streak,
                    **({"seed": seed} if seed else {}),
                }
                if verbose:
                    print(f"[WIN] {deck} Stake {stake} | Ante {st.ante} Round {st.round} | ${st.money} | {elapsed}s | Streak={st.profile_streak} | Jokers={[j.name or j.key for j in win_jokers]}")
                client.dismiss_win()
                return rec

            last_good = st
            if st.state_name != "BLIND_SELECT":
                blind_steps = 0
                blind_failed_cons.clear()
                blind_failed_cons_sell.clear()
                blind_failed_joker_sell.clear()
                blind_failed_reroll = False
            if "PACK" not in st.state_name and "BOOSTER" not in st.state_name:
                pack_steps = 0
                pack_failed_cons.clear()
                pack_failed_cons_sell.clear()
                pack_failed_joker_sell.clear()
            if st.state_name != "SHOP":
                shop_snap_logged = False
                pending_swap_buy = None
                if "PACK" not in st.state_name and "BOOSTER" not in st.state_name:
                    shop_bought_keys.clear()
                    shop_failed_cons.clear()
                    shop_failed_cons_sell.clear()
                    shop_failed_buy_use.clear()

            if st.state_name == "BLIND_SELECT":
                shop_steps = 0
                policy_shop_actions = 0
                blind_steps += 1
                st_bs = _mask_aux_failures(
                    st, blind_failed_cons, blind_failed_cons_sell, blind_failed_joker_sell, blind_failed_reroll
                )
                bdec = (
                    None
                    if blind_steps > 24
                    else (v2_search_mod.solve_blind_select(st_bs, v2_ctx) if use_search else solve_blind_select(st_bs))
                )
                bact = bdec.action if bdec is not None else "select_blind"
                breason = bdec.reason if bdec is not None else "blind_step_cap"
                try:
                    bname = (st.blind_choices.get("Boss") or {}).get("name") or "?"
                    if use_search:
                        nslot = st.blind_on_deck or "Small"
                        ntgt = float((st.blind_choices.get(nslot) or {}).get("chips_needed") or 0)
                        trace.append(
                            f"[A{st.ante} R{st.round} BLIND] {nslot}({ntgt:.0f}) Boss={bname} ${st.money} "
                            f"-> {bact} ({breason})"
                        )
                    else:
                        pwr, _, _ = score_lineup_for_shop(st, st.jokers)
                        p8 = project_ante8_power(st, st.jokers)
                        nslot, ntgt = _next_blind_target(st)
                        trace.append(
                            f"[A{st.ante} R{st.round} BLIND] {nslot}({ntgt:.0f}) Boss={bname} ${st.money} "
                            f"pwr={pwr:.0f} p8={p8:.0f} -> {bact} ({breason})"
                        )
                except Exception as exc:
                    trace.append(f"[A{st.ante} R{st.round} BLIND] ${st.money} -> {bact} (trace err: {exc})")
                do_select_blind = False
                if bact == "reroll_boss":
                    if blind_failed_reroll:
                        do_select_blind = True
                    else:
                        try:
                            st = client.reroll_boss()
                        except BridgeError as exc:
                            blind_failed_reroll = True
                            trace.append(f"[A{st.ante} R{st.round} BLIND] REROLL_BOSS_ERR {exc}")
                            st = client.get_state()
                elif bact == "sell_joker":
                    j_obj = next((j for i, j in enumerate(st.jokers, 1) if (j.index or i) == bdec.index), None)
                    fk_j = _item_fail_key(j_obj) if j_obj is not None else (0, f"idx:{bdec.index}")
                    if fk_j in blind_failed_joker_sell:
                        do_select_blind = True
                    else:
                        try:
                            st = client.sell_joker(bdec.index)
                        except BridgeError as exc:
                            blind_failed_joker_sell.add(fk_j)
                            trace.append(f"[A{st.ante} R{st.round} BLIND] SELL_JOKER_ERR {exc}")
                            st = client.get_state()
                elif bact in ("use", "use_consumable"):
                    c_obj = next((c for i, c in enumerate(st.consumables, 1) if (c.index or i) == bdec.index), None)
                    fk_c = _item_fail_key(c_obj) if c_obj is not None else (0, f"idx:{bdec.index}")
                    if fk_c in blind_failed_cons:
                        do_select_blind = True
                    else:
                        try:
                            st = client.use_consumable(bdec.index, getattr(bdec, "targets", None) or None)
                        except BridgeError as exc:
                            blind_failed_cons.add(fk_c)
                            trace.append(f"[A{st.ante} R{st.round} BLIND] USE_CONS_ERR {exc}")
                            st = client.get_state()
                elif bact in ("sell", "sell_consumable"):
                    c_obj = next((c for i, c in enumerate(st.consumables, 1) if (c.index or i) == bdec.index), None)
                    fk_c = _item_fail_key(c_obj) if c_obj is not None else (0, f"idx:{bdec.index}")
                    if fk_c in blind_failed_cons_sell:
                        do_select_blind = True
                    else:
                        try:
                            st = client.sell_consumable(bdec.index)
                        except BridgeError as exc:
                            blind_failed_cons_sell.add(fk_c)
                            trace.append(f"[A{st.ante} R{st.round} BLIND] SELL_CONS_ERR {exc}")
                            st = client.get_state()
                elif bact == "skip_blind":
                    blind_steps = 0
                    blind_failed_reroll = False
                    blind_failed_cons.clear()
                    blind_failed_cons_sell.clear()
                    blind_failed_joker_sell.clear()
                    if st.has_joker("j_hallucination") and (st.has_joker("j_blueprint") or st.has_joker("j_brainstorm")):
                        _maybe_reorder_utility(client, st, ["j_hallucination"])
                    st = client.skip_blind()
                else:
                    do_select_blind = True
                if do_select_blind:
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
                    st = client.select_blind()

            elif st.state_name == "SELECTING_HAND":
                v2_luch = getattr(v2_search_mod, "choose_luchador_sell", None) if use_search else None
                luch_idx = v2_luch(st, v2_ctx) if v2_luch is not None else _find_luchador_sell_index(st)
                if luch_idx is not None:
                    trace.append(f"[A{st.ante} R{st.round} {st.blind.name}] SELL_LUCHADOR")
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
                    trace.append(f"[A{st.ante} R{st.round} {st.blind.name}] SELL_PAREIDOLIA_ON_PLANT")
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
                    trace.append(f"[A{st.ante} R{st.round} {st.blind.name}] VERDANT_LEAF_SELL")
                    st = vl
                    continue

                cact = v2_search_mod.decide_in_round_consumable(st, v2_ctx) if use_search else decide_in_round_consumable(st)
                if cact is not None and cact.action in ("use", "use_consumable"):
                    trace.append(f"[A{st.ante} R{st.round} {st.blind.name}] USE_CONS {cact.reason}")
                    try:
                        st = client.use_consumable(cact.index, cact.targets or None)
                        continue
                    except BridgeError as exc:
                        trace.append(f"[A{st.ante} R{st.round} {st.blind.name}] USE_CONS_ERR {exc}")
                        st = client.get_state()
                        if known_jokers_cache:
                            st.known_jokers = known_jokers_cache
                        if acorn_assignments_cache:
                            st.acorn_assignments = acorn_assignments_cache
                elif cact is not None and cact.action in ("sell", "sell_consumable"):
                    trace.append(f"[A{st.ante} R{st.round} {st.blind.name}] SELL_CONS {cact.reason}")
                    try:
                        st = client.sell_consumable(cact.index)
                        continue
                    except BridgeError as exc:
                        trace.append(f"[A{st.ante} R{st.round} {st.blind.name}] SELL_CONS_ERR {exc}")
                        st = client.get_state()
                        if known_jokers_cache:
                            st.known_jokers = known_jokers_cache
                        if acorn_assignments_cache:
                            st.acorn_assignments = acorn_assignments_cache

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
                        trace.append(
                            f"[A{st.ante} R{st.round} {st.blind.name}] ACORN_REORDER order={acorn_ord} (cands={len(acorn_assignments_cache)})"
                        )
                        st = client.get_state()
                        if known_jokers_cache:
                            st.known_jokers = known_jokers_cache
                        st.acorn_assignments = acorn_assignments_cache

                if v4_shadow_fns is not None and v2_ctx is not None:
                    sw_v4 = v4_shadow_fns[1](v4_shadow_fns[0](st, v2_ctx))
                    hdec = solve_hand(st, shadow_weights=sw_v4)
                else:
                    hdec = solve_hand(st)
                try:
                    cnames = [
                        ("??" if st.hand[i - 1].hidden else f"{st.hand[i - 1].rank}{(st.hand[i - 1].suit or '?')[:1]}")
                        for i in hdec.card_indices
                        if 1 <= i <= len(st.hand)
                    ]
                    trace.append(
                        f"[A{st.ante} R{st.round} {st.blind.name}] H={st.hands_left} D={st.discards_left} "
                        f"chips={st.chips:.0f}/{st.blind.chips_needed} -> {hdec.action} cards={cnames} ({hdec.reason})"
                    )
                except Exception:
                    trace.append(f"[A{st.ante} R{st.round} {st.blind.name}] -> {hdec.action} ({hdec.reason})")
                if hdec.action == "discard":
                    discards_total += 1
                    st_before_disc = st
                    disc_cards = [st.hand[i - 1] for i in hdec.card_indices if 1 <= i <= len(st.hand)]
                    if acorn_assignments_cache and hdec.joker_order:
                        acorn_assignments_cache = permute_acorn_assignments(acorn_assignments_cache, hdec.joker_order)
                    st = client.discard(hdec.card_indices, hdec.joker_order)
                    if acorn_assignments_cache and any(j.hidden for j in st_before_disc.jokers):
                        acorn_assignments_cache = update_acorn_assignments_after_discard(
                            st, acorn_assignments_cache, disc_cards
                        )
                else:
                    hands_played_total += 1
                    st_before_play = st
                    chips_before = float(st.chips)
                    played_pos_set = {i - 1 for i in hdec.card_indices if 1 <= i <= len(st.hand)}
                    played_cards = [st.hand[i - 1] for i in hdec.card_indices if 1 <= i <= len(st.hand)]
                    held_cards = [c for idx0, c in enumerate(st.hand) if idx0 not in played_pos_set]
                    j_ordered = (
                        [st.jokers[i - 1] for i in hdec.joker_order if 1 <= i <= len(st.jokers)]
                        if hdec.joker_order
                        else list(st.jokers)
                    )
                    pred = score_hand(st, played_cards, held_cards, j_ordered)
                    st = client.play(hdec.card_indices, hdec.joker_order)
                    if st.state_name in ("SELECTING_HAND", "ROUND_EVAL") or st.chips >= chips_before:
                        actual_delta = int(round(st.chips - chips_before))
                        det_flag = 1 if (
                            pred.min_score == pred.max_score
                            and not any(c.hidden for c in played_cards + held_cards)
                            and not any(j.hidden for j in j_ordered)
                        ) else 0
                        trace.append(
                            f"[A{st_before_play.ante} R{st_before_play.round} {st_before_play.blind.name}] "
                            f"SCORE_CHECK hand={pred.hand_name} det={det_flag} "
                            f"min={pred.min_score} exp={int(round(pred.expected_score))} max={pred.max_score} actual={actual_delta}"
                        )
                    if acorn_assignments_cache and any(j.hidden for j in st_before_play.jokers):
                        acorn_assignments_cache = filter_acorn_assignments_after_play(
                            st_before_play, hdec.card_indices, hdec.joker_order, st, acorn_assignments_cache
                        )

            elif st.state_name == "ROUND_EVAL":
                st = client.cash_out()

            elif st.state_name == "SHOP":
                shop_steps += 1
                if isinstance(st.raw, dict) and shop_bought_keys:
                    st.raw["_shop_bought_keys"] = list(shop_bought_keys)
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
                        target_it = next(
                            (it for it in st.shop_jokers if it.key == want_key),
                            None,
                        )
                    if target_it is not None and (target_it.cost <= 0 or target_it.cost <= st.money - st.bankrupt_at):
                        target_idx = target_it.index or next(
                            (pos for pos, it in enumerate(st.shop_jokers, 1) if it is target_it), 1
                        )
                        if target_it.set == "Joker":
                            if len(st.jokers) < st.joker_slots or target_it.edition == "negative":
                                if not target_it.rental and target_it.key != "j_diet_cola":
                                    shop_bought_keys.add(target_it.key)
                                trace.append(f"  -> swap_complete_buy {target_it.name} (${target_it.cost})")
                                st = client.buy_card("jokers", target_idx, buy_and_use=False)
                                continue
                        elif want_use or target_it.set in ("Tarot", "Planet", "Spectral"):
                            fk_sw = _item_fail_key(target_it)
                            if fk_sw not in shop_failed_buy_use:
                                trace.append(f"  -> swap_complete_buy_and_use {target_it.name} (${target_it.cost})")
                                try:
                                    st = client.buy_card("jokers", target_idx, buy_and_use=True)
                                    continue
                                except BridgeError as exc:
                                    shop_failed_buy_use.add(fk_sw)
                                    trace.append(f"[A{st.ante} R{st.round} SHOP] SWAP_BUY_AND_USE_ERR {exc}")
                                    st = client.get_state()
                                    if st.state_name != "SHOP":
                                        continue
                                    if isinstance(st.raw, dict) and shop_bought_keys:
                                        st.raw["_shop_bought_keys"] = list(shop_bought_keys)
                max_pol_actions = 34 if st.ante == 8 else 24
                max_shop_steps = 56 if st.ante == 8 else 40
                if policy_shop_actions >= max_pol_actions or shop_steps > max_shop_steps:
                    _maybe_reorder_utility(client, st, ["j_perkeo"])
                    st = client.next_round()
                    continue
                st_solver = _mask_shop_failures(st, shop_failed_cons, shop_failed_buy_use, shop_failed_cons_sell)
                # Unified U(s) shop consumable decision (skipped once V2/V3 merges held consumables into solve_shop)
                if (not use_search) or (not getattr(v2_search_mod, "_SHOP_CONS_MERGED", False)):
                    cdec = v2_search_mod.decide_shop_consumable(st_solver, v2_ctx) if use_search else decide_shop_consumable(st_solver)
                    if cdec is not None:
                        if cdec.action == "sell_joker":
                            trace.append(f"[A{st.ante} R{st.round} SHOP] SELL_JOKER_CONS ({cdec.reason})")
                            try:
                                st = client.sell_joker(cdec.index)
                                continue
                            except BridgeError as exc:
                                trace.append(f"[A{st.ante} R{st.round} SHOP] SELL_JOKER_CONS_ERR {exc}")
                                st = client.get_state()
                                if st.state_name != "SHOP":
                                    continue
                                if isinstance(st.raw, dict) and shop_bought_keys:
                                    st.raw["_shop_bought_keys"] = list(shop_bought_keys)
                                st_solver = _mask_shop_failures(st, shop_failed_cons, shop_failed_buy_use, shop_failed_cons_sell)
                        elif cdec.action in ("sell", "sell_consumable"):
                            c_obj = next((c for i, c in enumerate(st.consumables, 1) if (c.index or i) == cdec.index), None)
                            fk_c = _item_fail_key(c_obj) if c_obj is not None else (0, f"idx:{cdec.index}")
                            if fk_c not in shop_failed_cons_sell:
                                trace.append(f"[A{st.ante} R{st.round} SHOP] SELL_CONS ({cdec.reason})")
                                try:
                                    st = client.sell_consumable(cdec.index)
                                    continue
                                except BridgeError as exc:
                                    shop_failed_cons_sell.add(fk_c)
                                    trace.append(f"[A{st.ante} R{st.round} SHOP] SELL_CONS_ERR {exc}")
                                    st = client.get_state()
                                    if st.state_name != "SHOP":
                                        continue
                                    if isinstance(st.raw, dict) and shop_bought_keys:
                                        st.raw["_shop_bought_keys"] = list(shop_bought_keys)
                                    st_solver = _mask_shop_failures(st, shop_failed_cons, shop_failed_buy_use, shop_failed_cons_sell)
                        else:
                            c_obj = next((c for i, c in enumerate(st.consumables, 1) if (c.index or i) == cdec.index), None)
                            fk_c = _item_fail_key(c_obj) if c_obj is not None else (0, f"idx:{cdec.index}")
                            if fk_c not in shop_failed_cons:
                                trace.append(f"[A{st.ante} R{st.round} SHOP] USE_CONS ({cdec.reason})")
                                try:
                                    st = client.use_consumable(cdec.index)
                                    continue
                                except BridgeError as exc:
                                    shop_failed_cons.add(fk_c)
                                    trace.append(f"[A{st.ante} R{st.round} SHOP] USE_CONS_ERR {exc}")
                                    st = client.get_state()
                                    if st.state_name != "SHOP":
                                        continue
                                    if isinstance(st.raw, dict) and shop_bought_keys:
                                        st.raw["_shop_bought_keys"] = list(shop_bought_keys)
                                    st_solver = _mask_shop_failures(st, shop_failed_cons, shop_failed_buy_use, shop_failed_cons_sell)

                if not shop_snap_logged:
                    if use_search:
                        trace.append(
                            f"[A{st.ante} R{st.round} SHOP] ${st.money} | Owned={[j.key for j in st.jokers]} "
                            f"| Offer={[it.key or it.name for it in st.shop_jokers]} "
                            f"| Boosters={[(b.name, b.cost) for b in st.shop_boosters]}"
                        )
                    else:
                        trace.append(_trace_shop_snapshot(st))
                    shop_snap_logged = True

                t_shop0 = time.perf_counter()
                if shop_policy is not None:
                    from balatro_ai.train.shop_transformer import choose_shop_action
                    sdec, _, _, _, _ = choose_shop_action(
                        st_solver,
                        model=shop_policy,
                        deterministic=True,
                        shop_actions_taken=policy_shop_actions,
                    )
                    if sdec.action == "next_round":
                        ov = choose_ante8_boss_shop_override(st_solver, shop_actions_taken=policy_shop_actions)
                        if ov is not None:
                            sdec = ov
                elif use_search:
                    sdec = v2_search_mod.solve_shop(st_solver, v2_ctx, shop_actions_taken=policy_shop_actions)
                else:
                    sdec = solve_shop(st_solver, shop_actions_taken=policy_shop_actions)
                if sdec.action not in ("use_consumable", "sell_consumable"):
                    policy_shop_actions += 1
                shop_ms.append((time.perf_counter() - t_shop0) * 1000.0)
                trace.append(f"  -> {sdec.action} {sdec.reason}")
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
                    buy_it = next((it for i, it in enumerate(st.shop_jokers, 1) if (it.index or i) == sdec.index), None)
                    fk_b = _item_fail_key(buy_it) if buy_it is not None else (0, f"idx:{sdec.index}")
                    if fk_b in shop_failed_buy_use:
                        trace.append(f"[A{st.ante} R{st.round} SHOP] SKIP_BLACKLISTED_BUY_USE {fk_b}")
                        _maybe_reorder_utility(client, st, ["j_perkeo"])
                        st = client.next_round()
                    else:
                        try:
                            st = client.buy_card(sdec.area, sdec.index, buy_and_use=True)
                        except BridgeError as exc:
                            shop_failed_buy_use.add(fk_b)
                            trace.append(f"[A{st.ante} R{st.round} SHOP] BUY_AND_USE_ERR {exc}")
                            st = client.get_state()
                elif sdec.action == "use_consumable":
                    c_obj = next((c for i, c in enumerate(st.consumables, 1) if (c.index or i) == sdec.index), None)
                    fk_c = _item_fail_key(c_obj) if c_obj is not None else (0, f"idx:{sdec.index}")
                    if fk_c in shop_failed_cons:
                        trace.append(f"[A{st.ante} R{st.round} SHOP] SKIP_BLACKLISTED_USE_CONS {fk_c}")
                        policy_shop_actions += 1
                        _maybe_reorder_utility(client, st, ["j_perkeo"])
                        st = client.next_round()
                    else:
                        try:
                            st = client.use_consumable(sdec.index)
                        except BridgeError as exc:
                            shop_failed_cons.add(fk_c)
                            trace.append(f"[A{st.ante} R{st.round} SHOP] USE_CONS_ERR {exc}")
                            st = client.get_state()
                elif sdec.action == "sell_consumable":
                    c_obj = next((c for i, c in enumerate(st.consumables, 1) if (c.index or i) == sdec.index), None)
                    fk_c = _item_fail_key(c_obj) if c_obj is not None else (0, f"idx:{sdec.index}")
                    if fk_c in shop_failed_cons_sell:
                        trace.append(f"[A{st.ante} R{st.round} SHOP] SKIP_BLACKLISTED_SELL_CONS {fk_c}")
                        policy_shop_actions += 1
                        _maybe_reorder_utility(client, st, ["j_perkeo"])
                        st = client.next_round()
                    else:
                        try:
                            st = client.sell_consumable(sdec.index)
                        except BridgeError as exc:
                            shop_failed_cons_sell.add(fk_c)
                            trace.append(f"[A{st.ante} R{st.round} SHOP] SELL_CONS_ERR {exc}")
                            st = client.get_state()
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
                    shop_snap_logged = False
                    shop_failed_buy_use.clear()
                    st = client.reroll_shop()
                else:
                    _maybe_reorder_utility(client, st, ["j_perkeo"])
                    st = client.next_round()

            elif "PACK" in st.state_name or "BOOSTER" in st.state_name:
                pack_steps += 1
                if pack_steps > 24:
                    pack_steps = 0
                    trace.append(f"[A{st.ante} R{st.round} PACK] PACK_STEP_CAP -> pack_skip")
                    st = client.pack_skip()
                    continue
                st_pk = _mask_aux_failures(st, pack_failed_cons, pack_failed_cons_sell, pack_failed_joker_sell)
                pdec = v2_search_mod.solve_pack(st_pk, v2_ctx) if use_search else solve_pack(st_pk)
                try:
                    pcards = []
                    for c in st.pack_cards:
                        label = c.get("key") or c.get("name")
                        if not label:
                            label = f"{c.get('rank') or '?'}{str(c.get('suit') or '')[:1]}"
                            extra_tags = [x for x in (c.get("seal"), c.get("enhancement")) if x and x != "none"]
                            if extra_tags:
                                label += "+" + "+".join(str(x) for x in extra_tags)
                        pcards.append((label, _fmt_dict_stickers(c)))
                    trace.append(f"[A{st.ante} R{st.round} PACK] cards={pcards} -> {pdec.action} ({pdec.reason})")
                except Exception:
                    trace.append(f"[A{st.ante} R{st.round} PACK] -> {pdec.action} ({pdec.reason})")
                if pdec.action == "sell_joker":
                    j_obj = next((j for i, j in enumerate(st.jokers, 1) if (j.index or i) == pdec.index), None)
                    fk_j = _item_fail_key(j_obj) if j_obj is not None else (0, f"idx:{pdec.index}")
                    if fk_j in pack_failed_joker_sell:
                        pack_steps = 0
                        st = client.pack_skip()
                    else:
                        try:
                            st = client.sell_joker(pdec.index)
                        except BridgeError as exc:
                            pack_failed_joker_sell.add(fk_j)
                            trace.append(f"[A{st.ante} R{st.round} PACK] SELL_JOKER_ERR {exc}")
                            st = client.get_state()
                elif pdec.action in ("sell", "sell_consumable"):
                    c_obj = next((c for i, c in enumerate(st.consumables, 1) if (c.index or i) == pdec.index), None)
                    fk_c = _item_fail_key(c_obj) if c_obj is not None else (0, f"idx:{pdec.index}")
                    if fk_c in pack_failed_cons_sell:
                        pack_steps = 0
                        st = client.pack_skip()
                    else:
                        try:
                            st = client.sell_consumable(pdec.index)
                        except BridgeError as exc:
                            pack_failed_cons_sell.add(fk_c)
                            trace.append(f"[A{st.ante} R{st.round} PACK] SELL_CONS_ERR {exc}")
                            st = client.get_state()
                elif pdec.action in ("use", "use_consumable"):
                    c_obj = next((c for i, c in enumerate(st.consumables, 1) if (c.index or i) == pdec.index), None)
                    fk_c = _item_fail_key(c_obj) if c_obj is not None else (0, f"idx:{pdec.index}")
                    if fk_c in pack_failed_cons:
                        pack_steps = 0
                        st = client.pack_skip()
                    else:
                        try:
                            st = client.use_consumable(pdec.index, pdec.targets or None)
                        except BridgeError as exc:
                            pack_failed_cons.add(fk_c)
                            trace.append(f"[A{st.ante} R{st.round} PACK] USE_CONS_ERR {exc}")
                            st = client.get_state()
                elif pdec.action == "pack_select":
                    pack_steps = 0
                    try:
                        st = client.pack_select(pdec.index, pdec.targets)
                    except BridgeError as exc:
                        trace.append(f"[A{st.ante} R{st.round} PACK] PACK_SELECT_ERR {exc}")
                        st = client.pack_skip()
                else:
                    pack_steps = 0
                    st = client.pack_skip()
            else:
                st = client.wait_ready(timeout=10.0)
    except BridgeError as exc:
        trace.append(f"[CRASH] BridgeError: {exc}")
        trace_path = _write_loss_trace(last_good, deck, stake, peak_money, trace)
        if verbose:
            print(f"[CRASH_TRACE] {trace_path}")
        raise

    trace.append("[CRASH] Exceeded 1500 steps in a single run")
    trace_path = _write_loss_trace(last_good, deck, stake, peak_money, trace)
    if verbose:
        print(f"[CRASH_TRACE] {trace_path}")
    raise BridgeError("Exceeded 1500 steps in a single run")


def _valid_speed_arg(val: str) -> str:
    v = val.strip().lower()
    if v in ("turbo", "normal"):
        return v
    if v.endswith("x"):
        try:
            if float(v[:-1]) > 0:
                return v
        except ValueError:
            pass
    raise argparse.ArgumentTypeError(
        f"Invalid --speed {val!r}; expected 'turbo', 'normal', or '<N>x' (e.g. 4x, 10x)"
    )


def main() -> int:
    parser = argparse.ArgumentParser(description="Balatro Gold Stake AI Runner")
    parser.add_argument("--verify-scorer", action="store_true", help="Run live differential scorer check")
    parser.add_argument("--hands", type=int, default=30, help="Number of deterministic hands for --verify-scorer")
    parser.add_argument("--benchmark", action="store_true", help="Benchmark decks on unseeded Gold Stake")
    parser.add_argument("--decks", type=str, default="b_yellow", help="Comma-separated deck keys")
    parser.add_argument("--runs", type=int, default=10, help="Runs per deck in benchmark")
    parser.add_argument("--deck", type=str, default="b_yellow", help="Deck key for single/streak runs")
    parser.add_argument("--stake", type=int, default=8, help="Stake level (8 = Gold Stake)")
    parser.add_argument("--target-streak", type=int, default=0, help="Stop once N consecutive wins are achieved")
    parser.add_argument("--speed", type=_valid_speed_arg, default="turbo", help="Speed mode (turbo, normal, 1x, 2x, 4x, 10x, ...)")
    parser.add_argument("--seeds", type=str, default="", help="Optional comma-separated fixed seeds for offline A/B benchmarking")
    parser.add_argument("--seed-prefix", type=str, default="", help="Optional seed prefix for offline A/B benchmarking (generates PREFIX0001..)")
    parser.add_argument("--port", type=int, default=12346, help="BalatroAIBridge TCP port")
    parser.add_argument("--profile", type=int, default=3, help="Balatro profile slot (2 or 3; never use 1)")
    parser.add_argument("--log-file", type=str, default="", help="Optional UTF-8 log file path to tee stdout/stderr")
    parser.add_argument("--shop-policy", type=str, default="", help="Optional trained BalatroShopTransformer .pt checkpoint path")
    parser.add_argument("--solver", choices=("v1", "v2", "v3", "v4"), default="v1", help="Macro solver backend (v1 heuristic, v2 value-guided, v3 policy-value MCTS, or v4 joint Bellman search)")
    parser.add_argument("--value-model", type=str, default="", help="Optional V2/V3/V4 .pt checkpoint path (or comma-separated ensemble spec)")
    parser.add_argument("--mcts-sims", type=int, default=96, help="V3 MCTS simulations per decision (default: 96)")
    parser.add_argument("--mcts-m-root", type=int, default=10, help="V3 Gumbel MCTS root candidate count (default: 10)")
    parser.add_argument("--mcts-depth", type=int, default=6, help="V3 MCTS max tree depth (default: 6)")
    parser.add_argument("--mcts-chance-draws", type=int, default=12, help="V3 MCTS chance-node draws (default: 12)")
    parser.add_argument("--pol-weight", type=float, default=0.015, help="V3/V4 KL-regularized policy weight (default: 0.015)")
    parser.add_argument("--q-temp", type=float, default=0.015, help="V3/V4 softmax Q temperature (default: 0.015)")
    parser.add_argument("--q-weight", type=float, default=0.25, help="V4 Dueling Q_theta blend weight (default: 0.25)")
    parser.add_argument("--v-shop-leaf-weight", type=float, default=0.50, help="V4 V_shop leaf blending weight (default: 0.50)")
    args = parser.parse_args()

    shop_policy = None
    if args.shop_policy:
        from balatro_ai.train.shop_transformer import load_shop_policy
        shop_policy, _ = load_shop_policy(args.shop_policy, device="cpu")
    value_model = None
    if args.solver == "v2" and args.value_model:
        from balatro_ai.solver_v2.value_model import load_value_model
        value_model, _ = load_value_model(args.value_model, device="cpu")
    elif args.solver == "v3" and args.value_model:
        from balatro_ai.solver_v3.policy_value_net import load_policy_value_model
        value_model, _ = load_policy_value_model(args.value_model, device="cpu")
    elif args.solver == "v4" and args.value_model:
        if "," in args.value_model or "@" in args.value_model:
            from balatro_ai.solver_v4.gpu_server_v4 import CPULiveV4Ensemble
            value_model = CPULiveV4Ensemble.from_spec(args.value_model, device="cpu")
        else:
            from balatro_ai.solver_v4.net_v4 import load_v4_model
            value_model, _ = load_v4_model(args.value_model, device="cpu")

    log_fh = None
    orig_stdout, orig_stderr = sys.stdout, sys.stderr
    if args.log_file:
        log_path = Path(args.log_file)
        log_path.parent.mkdir(parents=True, exist_ok=True)
        log_fh = log_path.open("w", encoding="utf-8", buffering=1)
        sys.stdout = _TeeStream(orig_stdout, log_fh)
        sys.stderr = _TeeStream(orig_stderr, log_fh)

    try:
        with BalatroClient(port=args.port) as client:
            st = client.wait_ready(timeout=20.0)
            if st.profile != args.profile:
                prof_name = "AI_BOT" if args.profile == 3 else f"AI_BOT_{args.profile}"
                client.switch_profile(profile=args.profile, name=prof_name, unlock_all=True)

            if args.verify_scorer:
                mismatches = verify_scorer_live(client, args.hands)
                return 0 if mismatches == 0 else 1

            if args.benchmark:
                raw_seeds = [s.strip() for s in args.seeds.split(",") if s.strip()]
                if raw_seeds:
                    seed_list: List[Optional[str]] = [raw_seeds[(i - 1) % len(raw_seeds)] for i in range(1, args.runs + 1)]
                elif args.seed_prefix:
                    seed_list = [f"{args.seed_prefix}{i:04d}" for i in range(1, args.runs + 1)]
                else:
                    seed_list = [None for _ in range(args.runs)]
                for d in [x.strip() for x in args.decks.split(",") if x.strip()]:
                    wins = 0
                    antes: List[int] = []
                    for i in range(1, args.runs + 1):
                        rec = run_one_game(client, deck=d, stake=args.stake, speed_mode=args.speed, verbose=True, seed=seed_list[i - 1], shop_policy=shop_policy, solver=args.solver, value_model=value_model, mcts_sims=args.mcts_sims, mcts_m_root=args.mcts_m_root, mcts_depth=args.mcts_depth, mcts_chance_draws=args.mcts_chance_draws, pol_weight=args.pol_weight, q_temp=args.q_temp, q_weight=args.q_weight, v_shop_leaf_weight=args.v_shop_leaf_weight)
                        _log_run(rec)
                        if rec["won"]:
                            wins += 1
                        antes.append(rec["ante"])
                    avg_ante = sum(antes) / max(1, len(antes))
                    print(f"=== BENCHMARK {d} (Stake {args.stake}): {wins}/{args.runs} wins ({100.0*wins/args.runs:.1f}%), avg Ante={avg_ante:.2f} ===")
                return 0

            if args.target_streak > 0:
                streak = 0
                total = 0
                wins = 0
                while streak < args.target_streak:
                    total += 1
                    rec = run_one_game(client, deck=args.deck, stake=args.stake, speed_mode=args.speed, verbose=True, shop_policy=shop_policy, solver=args.solver, value_model=value_model, mcts_sims=args.mcts_sims, mcts_m_root=args.mcts_m_root, mcts_depth=args.mcts_depth, mcts_chance_draws=args.mcts_chance_draws, pol_weight=args.pol_weight, q_temp=args.q_temp, q_weight=args.q_weight, v_shop_leaf_weight=args.v_shop_leaf_weight)
                    _log_run(rec)
                    if rec["won"]:
                        wins += 1
                        streak += 1
                    else:
                        streak = 0
                    print(f"Progress: run #{total} | streak={streak}/{args.target_streak} | total_wins={wins}/{total}")
                print(f"TARGET ACHIEVED: {streak} consecutive Stake {args.stake} wins on {args.deck}!")
                return 0

            rec = run_one_game(client, deck=args.deck, stake=args.stake, speed_mode=args.speed, verbose=True, shop_policy=shop_policy, solver=args.solver, value_model=value_model, mcts_sims=args.mcts_sims, mcts_m_root=args.mcts_m_root, mcts_depth=args.mcts_depth, mcts_chance_draws=args.mcts_chance_draws, pol_weight=args.pol_weight, q_temp=args.q_temp, q_weight=args.q_weight, v_shop_leaf_weight=args.v_shop_leaf_weight)
            _log_run(rec)
            return 0 if rec["won"] else 1
    finally:
        sys.stdout = orig_stdout
        sys.stderr = orig_stderr
        if log_fh is not None:
            log_fh.close()


if __name__ == "__main__":
    raise SystemExit(main())
