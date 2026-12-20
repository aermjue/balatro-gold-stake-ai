"""Deterministic parity & fixed-seed A/B regression CI for Balatro AI.

Inspired by `azazo1/balatro`'s step-by-step digest parity and replay CI discipline:
- `--check-scorer`: Verify deterministic `scorer.py` predictions against real `Balatro.exe` traces.
- `--check-sim`: Verify headless simulator determinism (step-by-step SHA-256 state digests),
  Gold Stake rule invariants (`b_yellow`/`b_blue`), live trace blind-target parity, and optional
  Rust engine (`balatro_engine`) cross-check when built.
- `--ab-seeds`: Paired fixed-seed A/B benchmark reporting full unfiltered metrics:
  win rate, avg Ante, A5+ rate, A1-3 early deaths, dead-with->=$17 cash, and paired win deltas.
- `--all`: Run pytest + `--check-scorer` + `--check-sim`.
"""
from __future__ import annotations

import argparse
import glob
import hashlib
import json
import os
import re
import subprocess
import sys
from concurrent.futures import ProcessPoolExecutor
from typing import Any, Dict, List, Optional, Sequence, Tuple

_REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from balatro_ai.engine.cards import GameState, base_blind_amount
from balatro_ai.sim.catalog import BLINDS
from balatro_ai.sim.env import HeadlessBalatroClient, run_headless_game
from balatro_ai.sim.rust_engine import compare_rust_and_python_seed, is_rust_engine_available
from balatro_ai.solver.consumable_solver import decide_in_round_consumable, solve_pack
from balatro_ai.solver.hand_solver import solve_hand
from balatro_ai.solver.shop_solver import solve_blind_select, solve_shop
from balatro_ai.tools.audit_scorer import audit_traces


def state_digest(st: GameState) -> str:
    """Compute a deterministic SHA-256 digest of the canonical GameState."""
    payload = {
        "state": st.state_name,
        "won": bool(st.won),
        "over": bool(st.game_over),
        "deck": st.deck,
        "stake": int(st.stake),
        "ante": int(st.ante),
        "round": int(st.round),
        "money": int(st.money),
        "chips": round(float(st.chips), 1),
        "hands_left": int(st.hands_left),
        "discards_left": int(st.discards_left),
        "blind": (st.blind.key, int(st.blind.chips_needed), bool(st.blind.disabled)),
        "hand": [
            (c.rank, c.suit, c.enhancement, c.edition, c.seal, c.debuff)
            for c in st.hand
        ],
        "jokers": [
            (
                j.key,
                j.edition,
                j.eternal,
                j.perishable,
                j.perish_tally,
                j.rental,
                round(float(j.ability.get("mult", 0.0) or 0.0), 3),
                round(float(j.ability.get("x_mult", 1.0) or 1.0), 3),
            )
            for j in st.jokers
        ],
        "consumables": [c.key for c in st.consumables],
        "shop_jokers": [(it.key, it.cost, it.edition, it.eternal, it.perishable, it.rental) for it in st.shop_jokers],
        "shop_boosters": [(b.key, b.cost) for b in st.shop_boosters],
        "shop_vouchers": [(v.key, v.cost) for v in st.shop_vouchers],
    }
    raw = json.dumps(payload, sort_keys=True, ensure_ascii=False).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()[:16]


def _replay_step_digests(deck: str, seed: str, max_steps: int = 80) -> List[str]:
    os.environ.setdefault("BALATRO_AI_FAST_SIM", "1")
    client = HeadlessBalatroClient(seed=seed)
    st = client.start_run(deck=deck, stake=8, seed=seed)
    digests = [state_digest(st)]
    for _ in range(max_steps):
        if st.won or st.game_over or st.state_name == "GAME_OVER":
            break
        if st.state_name == "BLIND_SELECT":
            bdec = solve_blind_select(st)
            if bdec.action == "reroll_boss":
                st = client.reroll_boss()
            elif bdec.action == "skip_blind":
                st = client.skip_blind()
            else:
                st = client.select_blind()
        elif st.state_name == "SELECTING_HAND":
            cons = decide_in_round_consumable(st)
            if cons is not None and cons.action == "use":
                st = client.use_consumable(cons.index, cons.targets or None)
            else:
                hdec = solve_hand(st)
                if hdec.action == "discard":
                    st = client.discard(hdec.card_indices, hdec.joker_order)
                else:
                    st = client.play(hdec.card_indices, hdec.joker_order)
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
            if pdec.action == "pack_select":
                st = client.pack_select(pdec.index, pdec.targets)
            elif pdec.action == "sell_joker":
                st = client.sell_joker(pdec.index)
            else:
                st = client.pack_skip()
        else:
            break
        digests.append(state_digest(st))
    return digests


def check_scorer_parity(
    trace_dir: str = "balatro_ai/logs/traces",
    min_acc: float = 0.985,
    allow_empty: bool = False,
) -> Tuple[bool, Dict[str, Any]]:
    total, mismatches = audit_traces(trace_dir, threshold=0.01)
    exact = total - len(mismatches)
    acc = (exact / total) if total > 0 else (1.0 if allow_empty else 0.0)
    hidden_or_rng_bosses = {"The Hook", "The House", "The Mark", "The Wheel", "The Fish"}
    det_mismatches = [m for m in mismatches if not any(b in m[1] for b in hidden_or_rng_bosses)]
    det_acc = ((total - len(det_mismatches)) / total) if total > 0 else (1.0 if allow_empty else 0.0)
    ok = bool(allow_empty) if total == 0 else (acc >= 0.98 and det_acc >= min_acc)
    summary = {
        "checked_plays": total,
        "exact_matches": exact,
        "accuracy": acc,
        "det_accuracy": det_acc,
        "mismatches": len(mismatches),
        "det_mismatches": len(det_mismatches),
        "min_acc": min_acc,
    }
    print(
        f"[CI:SCORER] checked={total} exact={exact} raw_acc={acc*100:.2f}% "
        f"det_acc={det_acc*100:.2f}% (det_mismatches={len(det_mismatches)}) -> {'PASS' if ok else 'FAIL'}"
    )
    return ok, summary


def check_live_trace_blind_targets(
    trace_dir: str = "balatro_ai/logs/traces",
    max_files: int = 80,
    stake: Optional[int] = None,
    allow_empty: bool = False,
) -> Tuple[bool, int, int]:
    """Cross-check Small/Big/Boss blind chip targets observed in live Balatro.exe logs vs simulator."""
    all_traces = sorted(glob.glob(os.path.join(trace_dir, "*.log")))
    traces = all_traces[-max_files:] if max_files > 0 else all_traces
    boss_name_to_mult: Dict[str, float] = {}
    for k, info in BLINDS.items():
        if k not in ("bl_small", "bl_big") and isinstance(info, dict) and info.get("name"):
            boss_name_to_mult[str(info["name"])] = float(info.get("mult", 2.0))

    probes: Dict[Tuple[str, int], HeadlessBalatroClient] = {}
    checked = 0
    mismatches = 0
    pat = re.compile(r"\[A(\d+) R\d+ BLIND\] (Small|Big|Boss)\((\d+)\) Boss=([^\$]+?)\s+\$")
    stake_pat = re.compile(r"Stake\s+(\d+)")

    for tp in traces:
        try:
            txt = open(tp, "r", encoding="utf-8", errors="replace").read()
        except OSError:
            continue
        m_stake = stake_pat.search(txt)
        if not m_stake:
            continue
        trace_stake = int(m_stake.group(1))
        if stake is not None and trace_stake != int(stake):
            continue
        is_plasma = "b_plasma" in txt
        deck_key = "b_plasma" if is_plasma else "b_yellow"
        probe_key = (deck_key, trace_stake)
        c_probe = probes.get(probe_key)
        if c_probe is None:
            c_probe = HeadlessBalatroClient(seed="BLIND_PARITY")
            c_probe._stake = trace_stake
            c_probe._deck = deck_key
            probes[probe_key] = c_probe

        for m in pat.finditer(txt):
            ante = int(m.group(1))
            slot = m.group(2)
            actual_tgt = int(m.group(3))
            boss_name = m.group(4).strip()
            if ante < 1 or ante > 8:
                continue
            base = c_probe._blind_amount(ante)
            expected_base = base_blind_amount(ante, trace_stake) * (2 if is_plasma else 1)
            if base != expected_base:
                mismatches += 1
                print(f"  [BLIND BASE MISMATCH] {os.path.basename(tp)} A{ante} S{trace_stake}: sim={base} formula={expected_base}")
                continue
            if slot == "Small":
                expected = int(base * 1.0)
            elif slot == "Big":
                expected = int(base * 1.5)
            else:
                mult = boss_name_to_mult.get(boss_name)
                if mult is None:
                    continue
                expected = int(base * mult)
            checked += 1
            if abs(expected - actual_tgt) > 1:
                mismatches += 1
                print(f"  [BLIND MISMATCH] {os.path.basename(tp)} A{ante} S{trace_stake} {slot} ({boss_name}): sim={expected} live={actual_tgt}")
    ok = bool(allow_empty) if checked == 0 else (mismatches == 0)
    print(f"[CI:BLIND_TARGETS] checked={checked} mismatches={mismatches} -> {'PASS' if ok else 'FAIL'}")
    return ok, checked, mismatches


def check_sim_parity(trace_dir: str = "balatro_ai/logs/traces") -> Tuple[bool, Dict[str, Any]]:
    # 1. Step-by-step deterministic digest check on both b_yellow and b_blue
    digest_ok = True
    digest_steps = 0
    for deck, seed in [("b_yellow", "CI_DIGEST_Y1"), ("b_blue", "CI_DIGEST_B1")]:
        d1 = _replay_step_digests(deck, seed, max_steps=60)
        d2 = _replay_step_digests(deck, seed, max_steps=60)
        digest_steps += len(d1)
        if d1 != d2:
            digest_ok = False
            print(f"  [DIGEST MISMATCH] {deck} {seed}: len1={len(d1)} len2={len(d2)}")
    print(f"[CI:DIGEST] steps={digest_steps} -> {'PASS' if digest_ok else 'FAIL'}")

    # 2. Gold Stake invariants check
    invariants_ok = True
    cy = HeadlessBalatroClient(seed="INV_Y")
    sy0 = cy.start_run(deck="b_yellow", stake=8, seed="INV_Y")
    sy1 = cy.select_blind()
    if not (sy0.money == 14 and sy1.hands_left == 4 and sy1.discards_left == 2):
        invariants_ok = False
        print(f"  [INVARIANT FAIL] b_yellow start: money={sy0.money} hands={sy1.hands_left} disc={sy1.discards_left}")

    cb = HeadlessBalatroClient(seed="INV_B")
    sb0 = cb.start_run(deck="b_blue", stake=8, seed="INV_B")
    sb1 = cb.select_blind()
    if not (sb0.money == 4 and sb1.hands_left == 5 and sb1.discards_left == 2):
        invariants_ok = False
        print(f"  [INVARIANT FAIL] b_blue start: money={sb0.money} hands={sb1.hands_left} disc={sb1.discards_left}")

    # First shop Buffoon pack check
    cy._chips = 999999.0
    cy._finish_blind_win()
    shop1 = cy.cash_out()
    if not any("Buffoon" in b.name for b in shop1.shop_boosters):
        invariants_ok = False
        print("  [INVARIANT FAIL] first shop missing guaranteed Buffoon Pack")

    # Eternal unsellable check
    ej = cy._add_joker("j_joker", eternal=True)
    if ej is not None and ej.can_sell:
        invariants_ok = False
        print("  [INVARIANT FAIL] eternal joker marked sellable")

    print(f"[CI:INVARIANTS] -> {'PASS' if invariants_ok else 'FAIL'}")

    # 3. Live trace blind-target cross-check
    blind_ok, blind_checked, blind_mismatches = check_live_trace_blind_targets(trace_dir)

    # 4. Optional Rust engine parity check
    rust_res = compare_rust_and_python_seed(seed="CI_RUST_01", deck="b_yellow", stake=8)
    if rust_res["available"]:
        rust_ok = bool(rust_res["ok"])
        print(f"[CI:RUST_ENGINE] checks={rust_res['checks']} -> {'PASS' if rust_ok else 'FAIL'}")
    else:
        rust_ok = True
        print("[CI:RUST_ENGINE] SKIP (balatro_engine wheel not built in this environment)")

    # 5. Cython _fast_core differential parity & speedup check
    fc_res = subprocess.run(
        [sys.executable, "-m", "pytest", "balatro_ai/tests/test_fast_core_parity.py", "-q"],
        cwd=_REPO_ROOT,
        capture_output=True,
        text=True,
    )
    fast_core_ok = fc_res.returncode == 0
    print(f"[CI:FAST_CORE] -> {'PASS' if fast_core_ok else 'FAIL'}")
    if not fast_core_ok:
        if fc_res.stdout:
            print(fc_res.stdout.strip())
        if fc_res.stderr:
            print(fc_res.stderr.strip())

    all_ok = digest_ok and invariants_ok and blind_ok and rust_ok and fast_core_ok
    return all_ok, {
        "digest_ok": digest_ok,
        "digest_steps": digest_steps,
        "invariants_ok": invariants_ok,
        "blind_ok": blind_ok,
        "blind_checked": blind_checked,
        "blind_mismatches": blind_mismatches,
        "rust": rust_res,
        "fast_core_ok": fast_core_ok,
    }


_V2_MODEL_CACHE: Dict[str, Any] = {}


def _init_ab_worker() -> None:
    os.environ.setdefault("BALATRO_AI_FAST_SIM", "1")
    try:
        import torch

        torch.set_num_threads(1)
    except ImportError:
        pass


def _load_policy_spec(spec: str) -> Dict[str, Any]:
    spec = spec.strip()
    if spec == "heuristic" or not spec:
        return {"kind": "heuristic", "path": ""}
    if spec == "v2":
        return {"kind": "v2", "path": ""}
    if ":" in spec:
        kind, path = spec.split(":", 1)
        return {"kind": kind.strip(), "path": path.strip()}
    return {"kind": "shop_policy", "path": spec}


def _ab_worker(args: Tuple[str, str, int, str]) -> Dict[str, Any]:
    os.environ.setdefault("BALATRO_AI_FAST_SIM", "1")
    policy_spec, deck, stake, seed = args
    parsed = _load_policy_spec(policy_spec)
    kind = parsed["kind"]
    path = parsed["path"]

    if kind == "v2":
        vm = None
        if path:
            vm = _V2_MODEL_CACHE.get(path)
            if vm is None:
                from balatro_ai.solver_v2.value_model import load_value_model

                vm, _ = load_value_model(path, device="cpu")
                _V2_MODEL_CACHE[path] = vm
        rec, _ = run_headless_game(deck=deck, stake=stake, seed=seed, solver="v2", value_model=vm)
        return rec

    shop_policy = None
    if kind == "shop_policy" and path:
        from balatro_ai.train.shop_transformer import load_shop_policy
        shop_policy, _ = load_shop_policy(path, device="cpu")

    rec, _ = run_headless_game(
        deck=deck,
        stake=stake,
        seed=seed,
        shop_policy=shop_policy,
    )
    return rec


def summarize_records(recs: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    n = max(1, len(recs))
    wins = sum(1 for r in recs if r.get("won"))
    avg_ante = sum(float(r.get("ante", 1)) for r in recs) / n
    a5p = sum(1 for r in recs if int(r.get("ante", 1)) >= 5)
    a13 = sum(1 for r in recs if not r.get("won") and int(r.get("ante", 1)) <= 3)
    dead_rich = sum(1 for r in recs if not r.get("won") and int(r.get("money", 0)) >= 17)
    return {
        "wins": wins,
        "games": len(recs),
        "win_rate": wins / n,
        "avg_ante": avg_ante,
        "a5_plus": a5p,
        "a5_plus_rate": a5p / n,
        "a1_3_early_deaths": a13,
        "dead_with_17plus": dead_rich,
    }


def run_ab_fixed_seeds(
    deck: str = "b_yellow",
    runs: int = 40,
    seed_prefix: str = "CI_AB",
    policy_a: str = "heuristic",
    policy_b: str = "heuristic",
    workers: int = 0,
    stake: int = 8,
) -> Dict[str, Any]:
    seeds = [f"{seed_prefix}_{deck}_{i:04d}" for i in range(runs)]
    n_workers = workers if workers > 0 else max(1, min(os.cpu_count() or 4, 16))

    tasks_a = [(policy_a, deck, stake, s) for s in seeds]
    tasks_b = [(policy_b, deck, stake, s) for s in seeds]

    if n_workers == 1:
        recs_a = [_ab_worker(t) for t in tasks_a]
        recs_b = [_ab_worker(t) for t in tasks_b]
    else:
        with ProcessPoolExecutor(max_workers=n_workers, initializer=_init_ab_worker) as ex:
            recs_a = list(ex.map(_ab_worker, tasks_a))
            recs_b = list(ex.map(_ab_worker, tasks_b))

    sa = summarize_records(recs_a)
    sb = summarize_records(recs_b)
    a_only = sum(1 for ra, rb in zip(recs_a, recs_b) if ra["won"] and not rb["won"])
    b_only = sum(1 for ra, rb in zip(recs_a, recs_b) if rb["won"] and not ra["won"])
    both = sum(1 for ra, rb in zip(recs_a, recs_b) if ra["won"] and rb["won"])
    ante_delta = sum(float(rb["ante"]) - float(ra["ante"]) for ra, rb in zip(recs_a, recs_b)) / max(1, len(seeds))

    print(f"\n=== FIXED-SEED PAIRED A/B ({deck} Stake {stake}, N={runs}, seeds={seed_prefix}*) ===")
    for label, spec, st in [("Policy A", policy_a, sa), ("Policy B", policy_b, sb)]:
        print(
            f"  {label} ({spec}): "
            f"win={st['wins']}/{st['games']} ({st['win_rate']*100:.1f}%) | "
            f"avgAnte={st['avg_ante']:.2f} | "
            f"A5+={st['a5_plus']}/{st['games']} ({st['a5_plus_rate']*100:.1f}%) | "
            f"A1-3_dead={st['a1_3_early_deaths']} | "
            f"dead>=$17={st['dead_with_17plus']}"
        )
    print(
        f"  Paired Delta (B - A): win_diff={sb['wins']-sa['wins']:+d} "
        f"(B_only={b_only}, A_only={a_only}, both={both}) | "
        f"mean_ante_delta={ante_delta:+.2f}"
    )
    return {"a": sa, "b": sb, "a_only": a_only, "b_only": b_only, "both": both, "ante_delta": ante_delta}


def main() -> int:
    ap = argparse.ArgumentParser(description="Parity & Fixed-Seed Regression CI for Balatro AI")
    ap.add_argument("--check-scorer", action="store_true", help="Verify deterministic scorer.py parity against live traces")
    ap.add_argument("--check-sim", action="store_true", help="Verify headless simulator digest determinism & invariants")
    ap.add_argument("--ab-seeds", action="store_true", help="Run paired fixed-seed A/B evaluation")
    ap.add_argument("--all", action="store_true", help="Run pytest + scorer parity + sim parity")
    ap.add_argument("--trace-dir", default="balatro_ai/logs/traces")
    ap.add_argument("--scorer-min-acc", type=float, default=0.985)
    ap.add_argument("--deck", default="b_yellow")
    ap.add_argument("--stake", type=int, default=8)
    ap.add_argument("--runs", type=int, default=40)
    ap.add_argument("--seed-prefix", default="CI_Y")
    ap.add_argument("--policy-a", default="heuristic")
    ap.add_argument("--policy-b", default="heuristic")
    ap.add_argument("--workers", type=int, default=0)
    args = ap.parse_args()

    if not any([args.check_scorer, args.check_sim, args.ab_seeds, args.all]):
        ap.print_help()
        return 0

    ok = True
    if args.all:
        res = subprocess.run([sys.executable, "-m", "pytest", "balatro_ai/tests/", "-q"])
        if res.returncode != 0:
            ok = False

    if args.all or args.check_scorer:
        s_ok, _ = check_scorer_parity(args.trace_dir, min_acc=args.scorer_min_acc)
        ok = ok and s_ok

    if args.all or args.check_sim:
        sim_ok, _ = check_sim_parity(args.trace_dir)
        ok = ok and sim_ok

    if args.ab_seeds:
        run_ab_fixed_seeds(
            deck=args.deck,
            runs=args.runs,
            seed_prefix=args.seed_prefix,
            policy_a=args.policy_a,
            policy_b=args.policy_b,
            workers=args.workers,
            stake=args.stake,
        )

    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
