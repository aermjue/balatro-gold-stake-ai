"""24-core self-play ExIt value collector, hybrid TD(lambda)-MC trainer, calibrator, and CLI."""
from __future__ import annotations
import argparse, contextlib, copy, hashlib, json, os, random, sys, time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple
import numpy as np, torch
import torch.nn.functional as F
from scipy.optimize import minimize_scalar
_REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if _REPO_ROOT not in sys.path: sys.path.insert(0, _REPO_ROOT)
from balatro_ai.engine.cards import GameState
from balatro_ai.sim.env import run_headless_game
from balatro_ai.solver_v2.benchmarks import CAL_SEEDS_100, VAL_SEEDS_500, _init_worker, _run_seed_batch, make_train_seeds, run_paired_benchmark, summarize_run_diagnostics
from balatro_ai.solver_v2.fast_sim import evaluate_combat, remaining_horizon
from balatro_ai.solver_v2.features import encode_owned_state, encode_owned_states_batch
from balatro_ai.solver_v2.search import V2SolverContext, _n_eff_for_base
from balatro_ai.solver_v2.value_model import BalatroValueNet, BootstrapValueV0, load_value_model, save_value_model
_WORKER_MODELS: Dict[Tuple[str, int], Any] = {}
_INT16_KEYS = frozenset({"boss_id", "joker_ids", "joker_cats", "cons_ids"})
_MODEL_KEYS = ("global_feats", "sim_feats", "boss_id", "owned_vouchers", "hand_feats", "joker_ids", "joker_cats", "joker_nums", "joker_sem", "cons_ids", "cons_nums", "pad_mask")
_TARGET_KEYS = ("survived_next", "reached_ante", "final_ante", "won_run", "next_j_pred")
_TRAIN_KEYS = _MODEL_KEYS + _TARGET_KEYS
_ALL_ROW_KEYS = _TRAIN_KEYS + ("ante", "game_idx")
def _get_worker_model(model_path: str) -> Any:
    if not model_path: return BootstrapValueV0()
    key = (model_path, os.stat(model_path).st_mtime_ns)
    if (cached := _WORKER_MODELS.get(key)) is not None: return cached
    for old_k in [k for k in _WORKER_MODELS if k[0] == model_path]: _WORKER_MODELS.pop(old_k, None)
    model, _ = load_value_model(model_path, device="cpu"); _WORKER_MODELS[key] = model; return model
def _collect_seed_worker(args: Tuple[int, str, str, int, str, float, float, float]) -> Tuple[Optional[Dict[str, np.ndarray]], float]:
    seed_i, seed, deck, stake, model_path, temperature, explore_margin, early_perturb_prob = args
    os.environ.setdefault("BALATRO_AI_FAST_SIM", "1")
    vm, seed_int = _get_worker_model(model_path), int.from_bytes(hashlib.blake2b(seed.encode("utf-8"), digest_size=8).digest(), "little")
    ctx = V2SolverContext(model=vm, n_sim_samples=10, booster_draws=12, reroll_draws=12, temperature=float(temperature), explore_margin=float(explore_margin), rng=random.Random(seed_int), early_perturb_prob=float(early_perturb_prob) if float(temperature) > 0.0 else 0.0)
    ep_rows: List[Tuple[Dict[str, np.ndarray], int, float]] = []
    def _on_blind_entry(st: GameState) -> None:
        is_term = int(st.ante) >= 8 and remaining_horizon(st)[0] == 0
        combat = evaluate_combat(st, n_samples=_n_eff_for_base(st, ctx), cache=ctx.combat_cache, need_clean=not is_term)
        enc = encode_owned_state(st, combat)
        j_pred = float(combat.p_next) if is_term else float(combat.p_next) * float(vm.score_full([(st, combat)])[0])
        ep_rows.append((enc, max(1, min(8, int(st.ante))), float(max(0.0, min(1.0, j_pred)))))
    rec, _ = run_headless_game(deck=deck, stake=stake, seed=seed, solver="v2", value_model=ctx, on_blind_entry=_on_blind_entry)
    won = 1.0 if rec.get("won") else 0.0
    if not (n_rows := len(ep_rows)): return None, won
    max_ante = 8 if won > 0.5 else max(1, min(8, max(int(rec.get("ante", 1)), max(a for _, a, _ in ep_rows))))
    ep: Dict[str, np.ndarray] = {k: np.stack([r[0][k] for r in ep_rows], axis=0).astype(np.int16 if k in _INT16_KEYS else (np.bool_ if k == "pad_mask" else np.float32), copy=False) for k in _MODEL_KEYS}
    surv, reach = np.ones((n_rows,), dtype=np.float32), np.zeros((n_rows, 8), dtype=np.float32)
    surv[-1] = won; reach[:, :max_ante] = 1.0
    ep["survived_next"], ep["reached_ante"] = surv, reach
    ep["final_ante"] = np.full((n_rows,), 9.0 if won > 0.5 else float(max_ante), dtype=np.float32)
    ep["won_run"] = np.full((n_rows,), won, dtype=np.float32)
    ep["next_j_pred"] = np.array([ep_rows[t + 1][2] if t < n_rows - 1 else won for t in range(n_rows)], dtype=np.float32)
    ep["ante"], ep["game_idx"] = np.array([ep_rows[t][1] for t in range(n_rows)], dtype=np.int16), np.full((n_rows,), seed_i, dtype=np.int32)
    return ep, won
def _empty_dataset() -> Dict[str, np.ndarray]:
    base = {k: (a := v.numpy()).astype(np.int16 if k in _INT16_KEYS else a.dtype, copy=False) for k, v in encode_owned_states_batch([]).items()}
    extra = (("survived_next", (0,), np.float32), ("reached_ante", (0, 8), np.float32), ("final_ante", (0,), np.float32), ("won_run", (0,), np.float32), ("next_j_pred", (0,), np.float32), ("ante", (0,), np.int16), ("game_idx", (0,), np.int32))
    return {**base, **{k: np.zeros(sh, dtype=dt) for k, sh, dt in extra}, "win_rate": np.array(0.0, dtype=np.float32)}
def collect_blind_entry_dataset(seeds: Sequence[str], deck: str, stake: int, model_path: str, temperature: float, workers: int = 24, out_npz: str = "", explore_margin: float = 0.08, early_perturb_prob: float = 0.0) -> Dict[str, np.ndarray]:
    """Collect strictly BLIND_ENTRY self-play trajectories across `seeds` and optionally save `.npz`."""
    tasks = [(i, s, deck, int(stake), model_path, float(temperature), float(explore_margin), float(early_perturb_prob)) for i, s in enumerate(seeds)]
    if not tasks: out = _empty_dataset()
    else:
        n_workers, t_col, eps, wins = max(1, min(int(workers), len(tasks))), time.perf_counter(), [], 0.0
        with (ProcessPoolExecutor(max_workers=n_workers, initializer=_init_worker) if n_workers > 1 else contextlib.nullcontext()) as ex:
            it = map(_collect_seed_worker, tasks) if ex is None else ex.map(_collect_seed_worker, tasks, chunksize=max(1, min(16, len(tasks) // (n_workers * 4))))
            for idx, (ep, won) in enumerate(it, 1):
                wins += won
                if ep is not None: eps.append(ep)
                if len(tasks) >= 1000 and (idx % 4000 == 0 or idx == len(tasks)):
                    dt = max(1e-6, time.perf_counter() - t_col); print(f"[collect {idx}/{len(tasks)}] WR={wins / idx * 100:.1f}% ({idx / dt:.1f} g/s, {dt:.1f}s)", flush=True)
        out = {k: np.concatenate([ep[k] for ep in eps], axis=0) for k in _ALL_ROW_KEYS} if eps else _empty_dataset()
        out["win_rate"] = np.array(wins / max(1, len(tasks)), dtype=np.float32)
    if out_npz: Path(out_npz).parent.mkdir(parents=True, exist_ok=True); np.savez_compressed(str(out_npz), **out)
    return out
def _to_torch_batch(arrs: Dict[str, np.ndarray], keys: Sequence[str]) -> Dict[str, torch.Tensor]:
    return {k: (lambda t: t.long() if k in _INT16_KEYS else (t.bool() if k == "pad_mask" else t.float()))(torch.from_numpy(np.ascontiguousarray(arrs[k]))) for k in keys}
def _td_targets(tensors: Dict[str, torch.Tensor], idx: torch.Tensor, td_lambda: float) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    sv, wn, nj = tensors["survived_next"][idx], tensors["won_run"][idx], tensors["next_j_pred"][idx]
    return sv > 0.5, (td_lambda * wn + (1.0 - td_lambda) * nj).clamp(0.0, 1.0), (td_lambda * wn + (1.0 - td_lambda) * (sv * nj)).clamp(0.0, 1.0)
def _by_game_val_mask(gkeys: np.ndarray, n_games: int, val_frac: float, rng: np.random.Generator) -> Optional[np.ndarray]:
    if float(val_frac) <= 0.0 or n_games < 10: return None
    val_flag = np.zeros(n_games, dtype=np.bool_)
    val_flag[rng.choice(n_games, size=min(n_games - 1, max(1, int(round(n_games * float(val_frac))))), replace=False)] = True
    return val_flag[gkeys]
def train_value_iteration(dataset_paths: Sequence[str], prev_ckpt: str, out_ckpt: str, td_lambda: float = 0.7, epochs: int = 10, batch_size: int = 512, lr: float = 1.5e-3, replay_prev_frac: float = 0.4, seed: int = 42, d_model: int = 64, num_layers: int = 2, dropout: float = 0.15, weight_decay: float = 1e-2, val_frac: float = 0.10, patience: int = 2) -> Dict[str, float]:
    """Train dual-mode BalatroValueNet with by-game validation early stopping and TD(lambda)-MC loss."""
    rng_np, chunks, gkeys, g_off, n_ds = np.random.default_rng(seed), [], [], 0, len(dataset_paths)
    for i, path in enumerate(dataset_paths):
        with np.load(path) as z:
            if (n := int(z["won_run"].shape[0])) == 0: continue
            if i == n_ds - 1: sel: Optional[np.ndarray] = None
            elif (k := max(0, min(n, int(round(n * float(replay_prev_frac)))))) == 0: continue
            else: sel = np.sort(rng_np.choice(n, size=k, replace=False)) if k < n else None
            chunks.append({key: (z[key] if sel is None else z[key][sel]) for key in _TRAIN_KEYS})
            g_arr = z["game_idx"] if "game_idx" in z.files else np.arange(n, dtype=np.int64)
            _, inv = np.unique(g_arr if sel is None else g_arr[sel], return_inverse=True)
            gkeys.append(inv + g_off); g_off += int(inv.max()) + 1
    if not chunks: raise ValueError("No training rows found across dataset_paths")
    tensors, gkeys_all = _to_torch_batch({k: np.concatenate([c[k] for c in chunks], axis=0) for k in _TRAIN_KEYS}, _TRAIN_KEYS), np.concatenate(gkeys, axis=0)
    del chunks, gkeys
    n_rows = int(tensors["won_run"].shape[0]); va_m_np = _by_game_val_mask(gkeys_all, g_off, val_frac, rng_np)
    va_idx, tr_idx = (torch.from_numpy(va_m_np).nonzero(as_tuple=False).squeeze(1), torch.from_numpy(~va_m_np).nonzero(as_tuple=False).squeeze(1)) if va_m_np is not None else (None, None)
    n_tr = n_rows if tr_idx is None else int(tr_idx.numel())
    if prev_ckpt and Path(prev_ckpt).exists():
        model, _ = load_value_model(prev_ckpt, device="cpu")
        with torch.no_grad(): model.temp_full.fill_(1.0); model.temp_fast.fill_(1.0)
        model.dropout = float(dropout)
        for mod in model.modules():
            if isinstance(mod, torch.nn.Dropout): mod.p = float(dropout)
            elif hasattr(mod, "attn_drop_p"): mod.attn_drop_p = float(dropout)
    else:
        torch.manual_seed(seed); model = BalatroValueNet(d_model=int(d_model), nhead=4, dim_ff=int(d_model) * 2, num_layers=int(num_layers), dropout=float(dropout))
    n_epochs, prev_threads = max(1, int(epochs)), torch.get_num_threads()
    torch.set_num_threads(min(8, max(1, os.cpu_count() or 4)))
    try:
        opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=n_epochs, eta_min=lr * 0.05)
        gen, epoch_losses, last_c, last_f, last_a = torch.Generator().manual_seed(seed), [], 0.0, 0.0, 0.0
        best_val, best_ep, best_sd, stale = float("inf"), 0, None, 0
        for ep in range(1, n_epochs + 1):
            model.train(); perm, tot_s, cond_s, fast_s, aux_s = (torch.randperm(n_tr, generator=gen) if tr_idx is None else tr_idx[torch.randperm(n_tr, generator=gen)]), 0.0, 0.0, 0.0, 0.0
            for start in range(0, n_tr, batch_size):
                idx = perm[start : start + batch_size]; bs, (surv, t_cond, t_fast) = int(idx.shape[0]), _td_targets(tensors, idx, td_lambda)
                out = model({k: tensors[k][idx] for k in _MODEL_KEYS})
                l_cond = F.binary_cross_entropy_with_logits(out["win_cond_logit"][surv], t_cond[surv]) if bool(surv.any()) else out["win_cond_logit"].sum() * 0.0
                l_fast = F.binary_cross_entropy_with_logits(out["win_fast_logit"], t_fast)
                l_aux = 0.5 * F.binary_cross_entropy_with_logits(out["reach_ante_logits"], tensors["reached_ante"][idx]) + 0.1 * F.huber_loss(out["expected_ante"], tensors["final_ante"][idx], delta=1.0)
                loss = l_cond + l_fast + l_aux
                opt.zero_grad(set_to_none=True); loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step()
                tot_s += float(loss.item()) * bs; cond_s += float(l_cond.item()) * bs; fast_s += float(l_fast.item()) * bs; aux_s += float(l_aux.item()) * bs
            sched.step(); tr_loss, last_c, last_f, last_a = tot_s / n_tr, cond_s / n_tr, fast_s / n_tr, aux_s / n_tr; epoch_losses.append(tr_loss)
            if va_idx is not None:
                model.eval(); vc_s, vn_c, vf_s, vn_f = 0.0, 0, 0.0, int(va_idx.numel())
                with torch.inference_mode():
                    for vs in range(0, vn_f, 2048):
                        vi = va_idx[vs : vs + 2048]; vo, (sm, tc, tf) = model({k: tensors[k][vi] for k in _MODEL_KEYS}), _td_targets(tensors, vi, td_lambda)
                        vf_s += float(F.binary_cross_entropy_with_logits(vo["win_fast_logit"], tf, reduction="sum").item())
                        if (nc := int(sm.sum().item())) > 0: vc_s, vn_c = vc_s + float(F.binary_cross_entropy_with_logits(vo["win_cond_logit"][sm], tc[sm], reduction="sum").item()), vn_c + nc
                val_cond, val_fast = vc_s / max(1, vn_c), vf_s / max(1, vn_f); val_loss = val_cond + val_fast
                if val_loss < best_val - 1e-5: best_val, best_ep, best_sd, stale = val_loss, ep, copy.deepcopy(model.state_dict()), 0
                else: stale += 1
                print(f"[train ep {ep}/{n_epochs}] tr_loss={tr_loss:.4f} val_cond={val_cond:.4f} val_fast={val_fast:.4f} (best={best_val:.4f})", flush=True)
                if patience > 0 and stale >= patience: break
    finally: torch.set_num_threads(prev_threads)
    if best_sd is not None: model.load_state_dict(best_sd)
    model.eval()
    metrics: Dict[str, float] = {"initial_loss": float(epoch_losses[0]), "final_loss": float(epoch_losses[-1]), "cond_loss": float(last_c), "fast_loss": float(last_f), "aux_loss": float(last_a), "val_loss": float(best_val if best_sd is not None else 0.0), "best_epoch": float(best_ep if best_sd is not None else len(epoch_losses)), "n_rows": float(n_rows), "epochs": float(len(epoch_losses))}
    save_value_model(model, out_ckpt, meta={"train": metrics, "td_lambda": float(td_lambda), "datasets": [str(p) for p in dataset_paths]})
    return metrics
def _fit_temperature(logits: np.ndarray, y: np.ndarray) -> float:
    if len(y) < 2 or float(np.min(y)) == float(np.max(y)): return 1.0
    res = minimize_scalar(lambda t: float(np.mean(np.logaddexp(0.0, np.clip(logits / t, -500.0, 500.0)) - y * np.clip(logits / t, -500.0, 500.0))), bounds=(1.0, 5.0), method="bounded")
    return float(np.clip(res.x, 1.0, 5.0)) if getattr(res, "success", True) else 1.0
def _brier_ece(probs: np.ndarray, y: np.ndarray, n_bins: int = 10) -> Tuple[float, float]:
    if not (n := len(y)): return 0.0, 0.0
    brier, ece = float(np.mean((probs - y) ** 2)), 0.0
    for b in range(n_bins):
        lo, hi = b / n_bins, (b + 1) / n_bins; m = (probs >= lo) & (probs <= hi if b == n_bins - 1 else probs < hi)
        if (cnt := int(m.sum())) > 0: ece += (cnt / n) * abs(float(np.mean(y[m])) - float(np.mean(probs[m])))
    return float(min(1.0, max(0.0, brier))), float(min(1.0, max(0.0, ece)))
def calibrate_temperatures_greedy(ckpt_path: str, deck: str, stake: int, workers: int = 24, seeds: Optional[Sequence[str]] = None) -> Dict[str, float]:
    """Run greedy tau=0 rollouts on CAL_SEEDS_100, fit dual temperatures, and log per-Ante Brier & ECE."""
    cal_seeds = list(CAL_SEEDS_100) if seeds is None else list(seeds)
    ds = collect_blind_entry_dataset(cal_seeds, deck=deck, stake=stake, model_path=ckpt_path, temperature=0.0, workers=workers)
    model, meta = load_value_model(ckpt_path, device="cpu"); n_rows, cond_parts, fast_parts = int(ds["won_run"].shape[0]), [], []
    with torch.inference_mode():
        for start in range(0, n_rows, 2048):
            out = model(_to_torch_batch({k: ds[k][start : start + 2048] for k in _MODEL_KEYS}, _MODEL_KEYS))
            cond_parts.append(out["win_cond_logit"].cpu().numpy()); fast_parts.append(out["win_fast_logit"].cpu().numpy())
    cond_logits = np.concatenate(cond_parts).astype(np.float64) if cond_parts else np.zeros((0,), dtype=np.float64)
    fast_logits = np.concatenate(fast_parts).astype(np.float64) if fast_parts else np.zeros((0,), dtype=np.float64)
    y, surv, ante = ds["won_run"].astype(np.float64), ds["survived_next"] > 0.5, ds["ante"].astype(np.int64)
    temp_full, temp_fast = _fit_temperature(cond_logits[surv], y[surv]), _fit_temperature(fast_logits, y)
    with torch.no_grad(): model.temp_full.fill_(temp_full); model.temp_fast.fill_(temp_fast)
    p_full, p_fast = 1.0 / (1.0 + np.exp(-np.clip(cond_logits / temp_full, -40.0, 40.0))), 1.0 / (1.0 + np.exp(-np.clip(fast_logits / temp_fast, -40.0, 40.0)))
    (bf, ef), (bs, es) = _brier_ece(p_full[surv], y[surv]), _brier_ece(p_fast, y)
    metrics: Dict[str, float] = {"temp_full": temp_full, "temp_fast": temp_fast, "cal_win_rate": float(ds["win_rate"]), "brier_full": bf, "ece_full": ef, "brier_fast": bs, "ece_fast": es}
    for bname, lo_a, hi_a in (("A1-3", 1, 3), ("A4-5", 4, 5), ("A6-8", 6, 8)):
        ma = (ante >= lo_a) & (ante <= hi_a); ms = ma & surv
        metrics[f"{bname}_brier_full"], metrics[f"{bname}_ece_full"] = _brier_ece(p_full[ms], y[ms])
        metrics[f"{bname}_brier_fast"], metrics[f"{bname}_ece_fast"] = _brier_ece(p_fast[ma], y[ma])
    meta["calibration"] = metrics; save_value_model(model, ckpt_path, meta=meta); return metrics
def main() -> int:
    ap = argparse.ArgumentParser(description="Balatro V2 ExIt Value Trainer & Calibration Pipeline")
    for flag, kw in (("--iter", {"type": int, "default": 1}), ("--deck", {"default": "b_yellow"}), ("--stake", {"type": int, "default": 3}), ("--games", {"type": int, "default": 20000}), ("--temp", {"type": float, "default": 0.015}), ("--explore-margin", {"type": float, "default": 0.035}), ("--early-perturb", {"type": float, "default": 0.03}), ("--td-lambda", {"type": float, "default": 0.7}), ("--epochs", {"type": int, "default": 10}), ("--batch-size", {"type": int, "default": 512}), ("--lr", {"type": float, "default": 1.5e-3}), ("--replay-prev-frac", {"type": float, "default": 0.4}), ("--workers", {"type": int, "default": 24}), ("--d-model", {"type": int, "default": 64}), ("--num-layers", {"type": int, "default": 2}), ("--dropout", {"type": float, "default": 0.15}), ("--weight-decay", {"type": float, "default": 1e-2}), ("--val-frac", {"type": float, "default": 0.10}), ("--patience", {"type": int, "default": 2}), ("--prev-ckpt", {"default": ""}), ("--prev-npz", {"default": ""}), ("--reuse-npz", {"default": ""}), ("--data-dir", {"default": "balatro_ai/solver_v2/checkpoints/data"}), ("--out", {"required": True}), ("--metrics-jsonl", {"default": "balatro_ai/solver_v2/checkpoints/exit_metrics.jsonl"}), ("--skip-eval", {"action": "store_true"}), ("--eval-seeds", {"type": int, "default": 500}), ("--eval-baseline", {"default": "v1"})): ap.add_argument(flag, **kw)
    args, t0 = ap.parse_args(), time.perf_counter()
    if args.reuse_npz and Path(args.reuse_npz).exists():
        cur_npz = args.reuse_npz
        with np.load(cur_npz) as z: col_rows, col_wr = int(z["won_run"].shape[0]), float(z["win_rate"]) if "win_rate" in z.files else 0.0
    else:
        cur_npz = str(Path(args.data_dir) / f"iter{args.iter}_s{args.stake}.npz")
        ds = collect_blind_entry_dataset(make_train_seeds(args.iter, args.games), deck=args.deck, stake=args.stake, model_path=args.prev_ckpt, temperature=args.temp, workers=args.workers, out_npz=cur_npz, explore_margin=args.explore_margin, early_perturb_prob=args.early_perturb)
        col_rows, col_wr = int(ds["won_run"].shape[0]), float(ds["win_rate"])
    prev_paths = [p.strip() for p in args.prev_npz.split(",") if p.strip() and Path(p.strip()).exists()]
    train_m = train_value_iteration(prev_paths + [cur_npz], prev_ckpt=args.prev_ckpt, out_ckpt=args.out, td_lambda=args.td_lambda, epochs=args.epochs, batch_size=args.batch_size, lr=args.lr, replay_prev_frac=args.replay_prev_frac, seed=42 + args.iter, d_model=args.d_model, num_layers=args.num_layers, dropout=args.dropout, weight_decay=args.weight_decay, val_frac=args.val_frac, patience=args.patience)
    cal_m, eval_m, mc_m = calibrate_temperatures_greedy(args.out, deck=args.deck, stake=args.stake, workers=args.workers), None, None
    if not args.skip_eval:
        eval_seeds = list(VAL_SEEDS_500[: args.eval_seeds])
        if args.eval_baseline and args.eval_baseline.lower() != "none":
            b_sol, b_mod = ("v2", args.eval_baseline[3:]) if args.eval_baseline.startswith("v2:") else (args.eval_baseline, "")
            ab = run_paired_benchmark(eval_seeds, deck=args.deck, stake=args.stake, solver_a=b_sol, solver_b="v2", workers=args.workers, model_a=b_mod, model_b=args.out)
            eval_m, mc_m = ab["summary_b"], {"baseline": args.eval_baseline, "summary_a": ab["summary_a"], **ab["mcnemar"]}
        else: eval_m = summarize_run_diagnostics(_run_seed_batch(eval_seeds, deck=args.deck, stake=args.stake, solver="v2", workers=args.workers, model_path=args.out))
    dt = time.perf_counter() - t0
    print(f"[ExIt iter={args.iter}] collect={col_rows} rows (WR={col_wr*100:.1f}%) | loss {train_m['initial_loss']:.4f}->{train_m['final_loss']:.4f} | T=({cal_m['temp_full']:.2f},{cal_m['temp_fast']:.2f}) ECE=({cal_m['ece_full']:.4f},{cal_m['ece_fast']:.4f}) calWR={cal_m['cal_win_rate']*100:.1f}% | {dt:.1f}s")
    if eval_m is not None: print(f"  VAL[{eval_m['wins']}/{eval_m['total_games']}={eval_m['win_rate']*100:.1f}%] avgAnte={eval_m['avg_ante']:.2f} A2$={eval_m['avg_a2_cash']:.1f} A3$={eval_m['avg_a3_cash']:.1f} xM={eval_m['avg_xmult_cnt']:.2f} Blue={eval_m['avg_blue_seals']:.2f} shop_ms={eval_m['mean_shop_ms']:.1f}(p99={eval_m['p99_shop_ms']:.1f}) deaths={eval_m['death_by_ante']}")
    if mc_m is not None: print(f"  McNemar vs {mc_m['baseline']}: delta={mc_m['win_rate_delta']*100:+.2f}% (+{mc_m['b_only_wins']}/-{mc_m['a_only_wins']}, p={mc_m['p_value']:.4g})")
    mpath = Path(args.metrics_jsonl); mpath.parent.mkdir(parents=True, exist_ok=True)
    with mpath.open("a", encoding="utf-8") as fh: fh.write(json.dumps({"iter": args.iter, "deck": args.deck, "stake": args.stake, "games": args.games, "ckpt": args.out, "elapsed_s": dt, "train": train_m, "calibration": cal_m, "eval": eval_m, "mcnemar": mc_m}, ensure_ascii=False) + "\n")
    return 0
if __name__ == "__main__": raise SystemExit(main())
