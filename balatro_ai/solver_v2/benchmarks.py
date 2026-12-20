"""Frozen seed benchmarks, McNemar paired A/B harness, and diagnostic telemetry for V2."""
from __future__ import annotations
import argparse, json, os, sys, time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple
import numpy as np
from scipy.stats import binomtest
_REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if _REPO_ROOT not in sys.path: sys.path.insert(0, _REPO_ROOT)
from balatro_ai.sim.env import run_headless_game
VAL_SEEDS_500: Tuple[str, ...] = tuple(f"V500_{i:04d}" for i in range(500))
CAL_SEEDS_100: Tuple[str, ...] = tuple(f"C100_{i:04d}" for i in range(100))
_RESERVED_EVAL_SEEDS = frozenset(VAL_SEEDS_500) | frozenset(CAL_SEEDS_100)
_MODEL_CACHE: Dict[str, Any] = {}
def make_train_seeds(iteration: int, count: int) -> List[str]:
    """Return deterministic training seeds strictly disjoint from VAL_SEEDS_500 and CAL_SEEDS_100."""
    if iteration < 0: raise ValueError(f"iteration must be >= 0, got {iteration}")
    if count < 0: raise ValueError(f"count must be >= 0, got {count}")
    seeds = [f"T{iteration:02d}_{idx:05d}" for idx in range(count)]
    if any(s in _RESERVED_EVAL_SEEDS for s in seeds): raise RuntimeError("Training seed collided with frozen validation or calibration suite")
    return seeds
def mcnemar_exact_p(wins_a: Sequence[bool], wins_b: Sequence[bool]) -> Tuple[int, int, float]:
    """Exact two-sided McNemar test returning (b_only_wins, a_only_wins, two_sided_p)."""
    if len(wins_a) != len(wins_b): raise ValueError(f"Paired sequences must have equal length ({len(wins_a)} != {len(wins_b)})")
    b_only = sum(1 for a, b in zip(wins_a, wins_b) if (not bool(a)) and bool(b))
    a_only = sum(1 for a, b in zip(wins_a, wins_b) if bool(a) and (not bool(b)))
    discordant = b_only + a_only
    return (0, 0, 1.0) if discordant == 0 else (b_only, a_only, float(binomtest(b_only, n=discordant, p=0.5, alternative="two-sided").pvalue))
def summarize_run_diagnostics(records: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    """Aggregate headless run records into the V2 diagnostic dashboard."""
    death_by_ante: Dict[str, int] = {f"A{a}": 0 for a in range(1, 9)}
    n, d = len(records), max(1, len(records))
    wins, losses = sum(1 for r in records if bool(r.get("won"))), [r for r in records if not r.get("won")]
    for r in losses: akey = f"A{int(r.get('ante', 1))}"; death_by_ante[akey] = death_by_ante.get(akey, 0) + 1
    a2_vals = [float(r["a2_cash"]) for r in records if r.get("a2_cash") is not None]
    a3_vals = [float(r["a3_cash"]) for r in records if r.get("a3_cash") is not None]
    shop_ms_all = [float(ms) for r in records for ms in (r.get("shop_ms") or [])]
    return {"total_games": n, "wins": wins, "win_rate": wins / d, "avg_ante": sum(float(r.get("ante", 1)) for r in records) / d, "death_by_ante": death_by_ante, "avg_a2_cash": (sum(a2_vals) / len(a2_vals)) if a2_vals else 0.0, "avg_a3_cash": (sum(a3_vals) / len(a3_vals)) if a3_vals else 0.0, "avg_xmult_cnt": sum(float(r.get("xmult_cnt", 0)) for r in records) / d, "loss_zero_xmult_rate": (sum(1 for r in losses if int(r.get("xmult_cnt", 0)) == 0) / len(losses)) if losses else 0.0, "avg_blue_seals": sum(float(r.get("blue_seals", 0)) for r in records) / d, "avg_steel": sum(float(r.get("steel", 0)) for r in records) / d, "avg_glass": sum(float(r.get("glass", 0)) for r in records) / d, "reroll_over_pack_rate": sum(1 for r in records if bool(r.get("reroll_over_pack"))) / d, "mean_shop_ms": (sum(shop_ms_all) / len(shop_ms_all)) if shop_ms_all else 0.0, "p99_shop_ms": float(np.percentile(shop_ms_all, 99)) if shop_ms_all else 0.0}
def _init_worker() -> None:
    os.environ.setdefault("BALATRO_AI_FAST_SIM", "1")
    try: import torch; torch.set_num_threads(1)
    except ImportError: pass
def _load_value_model(model_path: str) -> Any:
    if not model_path: return None
    if (cached := _MODEL_CACHE.get(model_path)) is not None: return cached
    from balatro_ai.solver_v2.value_model import load_value_model
    model, _ = load_value_model(model_path, device="cpu"); _MODEL_CACHE[model_path] = model; return model
def _run_seed_worker(args: Tuple[str, int, str, str, str]) -> Dict[str, Any]:
    os.environ.setdefault("BALATRO_AI_FAST_SIM", "1"); deck, stake, seed, solver, model_path = args
    return run_headless_game(deck=deck, stake=stake, seed=seed, solver=solver, value_model=_load_value_model(model_path) if model_path else None)[0]
def _run_seed_batch(seeds: Sequence[str], deck: str, stake: int, solver: str, workers: int, model_path: str = "") -> List[Dict[str, Any]]:
    tasks = [(deck, stake, s, solver, model_path) for s in seeds]
    if not tasks: return []
    n_workers = max(1, min(int(workers), len(tasks)))
    if n_workers == 1: return [_run_seed_worker(t) for t in tasks]
    with ProcessPoolExecutor(max_workers=n_workers, initializer=_init_worker) as ex: return list(ex.map(_run_seed_worker, tasks, chunksize=1))
def run_paired_benchmark(seeds: Sequence[str], deck: str, stake: int, solver_a: str, solver_b: str, workers: int = 24, model_a: str = "", model_b: str = "") -> Dict[str, Any]:
    """Run paired fixed-seed evaluation comparing solver_a vs solver_b with exact McNemar test."""
    t0 = time.perf_counter()
    records_a = _run_seed_batch(seeds, deck=deck, stake=stake, solver=solver_a, workers=workers, model_path=model_a)
    records_b = _run_seed_batch(seeds, deck=deck, stake=stake, solver=solver_b, workers=workers, model_path=model_b)
    elapsed_s, summary_a, summary_b = time.perf_counter() - t0, summarize_run_diagnostics(records_a), summarize_run_diagnostics(records_b)
    b_only, a_only, p_val = mcnemar_exact_p([bool(r.get("won")) for r in records_a], [bool(r.get("won")) for r in records_b])
    return {"deck": deck, "stake": int(stake), "num_seeds": len(seeds), "solver_a": solver_a, "solver_b": solver_b, "model_a": model_a, "model_b": model_b, "summary_a": summary_a, "summary_b": summary_b, "mcnemar": {"b_only_wins": b_only, "a_only_wins": a_only, "p_value": p_val, "win_rate_delta": summary_b["win_rate"] - summary_a["win_rate"]}, "elapsed_s": elapsed_s, "records_a": records_a, "records_b": records_b}
def _select_seeds(runs: int, suite: str) -> List[str]:
    pool = CAL_SEEDS_100 if suite == "cal" else VAL_SEEDS_500
    return list(pool[:runs]) if runs <= len(pool) else list(pool) + [f"B{runs:04d}_{i:04d}" for i in range(runs - len(pool))]
def _print_summary(label: str, s: Dict[str, Any]) -> None:
    print(f"[{label}] {s['wins']}/{s['total_games']} ({s['win_rate'] * 100:.1f}%) | avgAnte={s['avg_ante']:.2f} | A2$={s['avg_a2_cash']:.1f} A3$={s['avg_a3_cash']:.1f} | xMult={s['avg_xmult_cnt']:.2f} (0-xMult loss={s['loss_zero_xmult_rate'] * 100:.1f}%) | Blue={s['avg_blue_seals']:.2f} Steel={s['avg_steel']:.2f} Glass={s['avg_glass']:.2f} | reroll>pack={s['reroll_over_pack_rate'] * 100:.1f}% | shop_ms mean={s['mean_shop_ms']:.1f} p99={s['p99_shop_ms']:.1f}")
    print(f"  deaths={s['death_by_ante']}")
def main() -> int:
    ap = argparse.ArgumentParser(description="Balatro AI V2 Benchmark & Phase 0 Audit Harness")
    for flag, kw in (("--mode", {"choices": ["baseline-audit", "ab"], "default": "baseline-audit"}), ("--deck", {"default": "b_yellow"}), ("--stake", {"type": int, "default": 3}), ("--runs", {"type": int, "default": None}), ("--workers", {"type": int, "default": 24}), ("--seed-suite", {"choices": ["val", "cal"], "default": "val"}), ("--solver", {"default": "v1"}), ("--model", {"default": ""}), ("--solver-a", {"default": "v1"}), ("--solver-b", {"default": "v2"}), ("--model-a", {"default": ""}), ("--model-b", {"default": ""}), ("--out", {"default": None})): ap.add_argument(flag, **kw)
    args = ap.parse_args(); runs = args.runs if args.runs is not None else (200 if args.mode == "baseline-audit" else 500); seeds = _select_seeds(runs, args.seed_suite)
    if args.mode == "baseline-audit":
        t0 = time.perf_counter(); records = _run_seed_batch(seeds, deck=args.deck, stake=args.stake, solver=args.solver, workers=args.workers, model_path=args.model)
        elapsed_s, summary = time.perf_counter() - t0, summarize_run_diagnostics(records)
        _print_summary(f"AUDIT {args.solver} {args.deck} S{args.stake}", summary); print(f"Elapsed: {elapsed_s:.2f}s ({len(records) / max(1e-6, elapsed_s):.2f} games/s, workers={args.workers})")
        out_path = Path(args.out if args.out is not None else f"balatro_ai/logs/phase0_sim_baseline_{args.solver}_s{args.stake}_{runs}.json"); out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps({"mode": "baseline-audit", "deck": args.deck, "stake": args.stake, "solver": args.solver, "runs": len(records), "workers": args.workers, "elapsed_s": elapsed_s, "summary": summary, "records": records}, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"Saved audit JSON -> {out_path}"); return 0
    res = run_paired_benchmark(seeds=seeds, deck=args.deck, stake=args.stake, solver_a=args.solver_a, solver_b=args.solver_b, workers=args.workers, model_a=args.model_a, model_b=args.model_b)
    _print_summary(f"A:{args.solver_a}", res["summary_a"]); _print_summary(f"B:{args.solver_b}", res["summary_b"]); mc = res["mcnemar"]
    print(f"[McNemar] delta={mc['win_rate_delta'] * 100:+.2f}% (B_only={mc['b_only_wins']}, A_only={mc['a_only_wins']}, p={mc['p_value']:.4g}) in {res['elapsed_s']:.2f}s")
    if args.out: out_path = Path(args.out); out_path.parent.mkdir(parents=True, exist_ok=True); out_path.write_text(json.dumps(res, indent=2, ensure_ascii=False), encoding="utf-8"); print(f"Saved A/B JSON -> {out_path}")
    return 0
if __name__ == "__main__": raise SystemExit(main())
