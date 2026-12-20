"""Parallel multi-window live Balatro benchmark runner (no headless simulator)."""
from __future__ import annotations

import argparse
import ctypes
import json
import math
import multiprocessing as mp
import os
import queue
import re
import shutil
import sys
import time
import traceback
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("BALATRO_AI_FAST_SIM", "0")

SCRIPTS_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPTS_DIR.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


def _set_below_normal() -> None:
    if os.name != "nt":
        return
    k32 = ctypes.WinDLL("kernel32", use_last_error=True)
    k32.GetCurrentProcess.restype = ctypes.c_void_p
    k32.SetPriorityClass.argtypes = [ctypes.c_void_p, ctypes.c_uint32]
    k32.SetPriorityClass.restype = ctypes.c_bool
    k32.GetPriorityClass.argtypes = [ctypes.c_void_p]
    k32.GetPriorityClass.restype = ctypes.c_uint32
    h = k32.GetCurrentProcess()
    ok = k32.SetPriorityClass(h, 0x00004000)
    got = k32.GetPriorityClass(h)
    if not (ok and got == 0x00004000):
        raise RuntimeError(f"BelowNormal priority check failed: ok={ok} got={hex(got)}")


def _atomic_write_json(path: Path, data: Any) -> None:
    tmp = path.with_name(f"{path.name}.{os.getpid()}.tmp")
    tmp.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")
    os.replace(str(tmp), str(path))


def _wilson_ci95(wins: int, total: int) -> Tuple[float, float]:
    """Return exact 95% Wilson score interval (lo_pct, hi_pct) in [0.0, 100.0]."""
    if total <= 0:
        return (0.0, 0.0)
    z = 1.959963984540054
    p = wins / total
    z2 = z * z
    denom = 1.0 + z2 / total
    center = (p + z2 / (2.0 * total)) / denom
    half = (z / denom) * math.sqrt((p * (1.0 - p) + z2 / (4.0 * total)) / total)
    lo = 0.0 if wins <= 0 else max(0.0, center - half) * 100.0
    hi = 100.0 if wins >= total else min(1.0, center + half) * 100.0
    return (lo, hi)


def _shop_ms_stats(vals: Sequence[float]) -> Tuple[float, float]:
    if not vals:
        return 0.0, 0.0
    s = sorted(float(v) for v in vals)
    mean_v = round(sum(s) / len(s), 2)
    pos = 0.99 * (len(s) - 1)
    lo = int(pos)
    hi = min(len(s) - 1, lo + 1)
    p99_v = round(s[lo] + (pos - lo) * (s[hi] - s[lo]), 2)
    return mean_v, p99_v


_SPEED_NUM_RE = re.compile(r"^(?:\d+(?:\.\d+)?|\.\d+)$")
_VALID_NAMED_SPEEDS = ("turbo", "normal", "instant")


def _normalize_speed(raw: str) -> str:
    """Normalize speed string: strip/lower, map bare positive number '20' -> '20x', reject malformed inputs."""
    if not isinstance(raw, str):
        raise ValueError(f"Invalid --speed {raw!r}; expected string")
    v = raw.strip().lower()
    if v in _VALID_NAMED_SPEEDS:
        return v
    num_str = v[:-1] if v.endswith("x") else v
    if _SPEED_NUM_RE.fullmatch(num_str):
        val = float(num_str)
        if math.isfinite(val) and val > 0.0:
            return f"{num_str}x"
    raise ValueError(
        f"Invalid --speed {raw!r}; expected 'turbo', 'normal', 'instant', or positive '<N>x' (e.g. 20x)"
    )


def _valid_speed_arg(raw: str) -> str:
    try:
        return _normalize_speed(raw)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(str(exc)) from exc


def _parse_value_model_spec(spec: str) -> Tuple[List[str], float, str]:
    """Parse 'm0.pt,m1.pt[@[L|P]<beta>]' matching gpu_infer_server.py."""
    mod_part, beta, lcb_mode = spec, 0.0, "prob"
    if "@" in spec:
        cand_mod, beta_s = spec.rsplit("@", 1)
        bs = beta_s.strip()
        if bs and "/" not in bs and "\\" not in bs:
            mod_part = cand_mod
            if bs[0] in ("L", "l"):
                lcb_mode = "logit"
                beta = float(bs[1:]) if bs[1:] else 0.0
            elif bs[0] in ("P", "p"):
                lcb_mode = "prob"
                beta = float(bs[1:]) if bs[1:] else 0.0
            else:
                lcb_mode = "prob"
                beta = float(bs)
    paths = [p.strip() for p in mod_part.split(",") if p.strip()]
    return paths, beta, lcb_mode


def _resolve_ckpt_path(raw: str) -> Path:
    p = Path(raw)
    if p.exists():
        return p
    for base in (
        REPO_ROOT,
        REPO_ROOT / "balatro_ai" / "solver_v2" / "checkpoints",
        REPO_ROOT / "balatro_ai" / "solver_v3" / "checkpoints",
        REPO_ROOT / "balatro_ai" / "solver_v4" / "checkpoints",
    ):
        cand = base / raw
        if cand.exists():
            return cand
    return p


class CPULiveEnsemble:
    """Duck-typed BalatroValueNet ensemble encoding states ONCE across mixed architectures."""

    def __init__(self, models: Sequence[Any], lcb_mode: str = "prob", ucb_beta: float = 0.0) -> None:
        import numpy as np
        import torch
        from balatro_ai.solver_v2 import features as v2_features

        if not models:
            raise ValueError("CPULiveEnsemble requires at least 1 model")
        self.models = list(models)
        self.lcb_mode = "logit" if str(lcb_mode).strip().lower() in ("logit", "l", "1") else "prob"
        self.ucb_beta = float(ucb_beta)
        self._np = np
        self._torch = torch
        self._features = v2_features

    def _reduce(self, logits_kb: Any) -> Any:
        torch = self._torch
        if self.lcb_mode == "logit":
            mu_z = logits_kb.mean(dim=0)
            if self.ucb_beta != 0.0:
                mu_z = mu_z + self.ucb_beta * logits_kb.std(dim=0, unbiased=False)
            out = torch.sigmoid(mu_z)
        else:
            probs = torch.sigmoid(logits_kb)
            mu_p = probs.mean(dim=0)
            if self.ucb_beta != 0.0:
                out = (mu_p + self.ucb_beta * probs.std(dim=0, unbiased=False)).clamp(1e-4, 1.0 - 1e-4)
            else:
                out = mu_p
        return out.cpu().numpy().astype(self._np.float32, copy=False)

    def score_fast_batch(self, batch: Dict[str, Any]) -> Any:
        torch = self._torch
        with torch.inference_mode():
            zs = [
                m.fast_win_head(m._encode_cls(batch)).squeeze(-1) / m.temp_fast.clamp(min=1e-3)
                for m in self.models
            ]
            return self._reduce(torch.stack(zs, dim=0))

    def score_fast(self, states: Sequence[Any]) -> Any:
        if not states:
            return self._np.zeros((0,), dtype=self._np.float32)
        batch = self._features.encode_owned_states_batch(states)
        dev = self.models[0].temp_fast.device
        if dev.type != "cpu":
            batch = {k: v.to(dev) for k, v in batch.items()}
        return self.score_fast_batch(batch)

    def score_full(self, states: Sequence[Tuple[Any, Any]]) -> Any:
        if not states:
            return self._np.zeros((0,), dtype=self._np.float32)
        torch = self._torch
        batch = self._features.encode_owned_states_batch([s for s, _ in states], [c for _, c in states])
        dev = self.models[0].temp_full.device
        if dev.type != "cpu":
            batch = {k: v.to(dev) for k, v in batch.items()}
        with torch.inference_mode():
            zs = [
                m._win_cond_logit(m._encode_cls(batch), batch) / m.temp_full.clamp(min=1e-3)
                for m in self.models
            ]
            return self._reduce(torch.stack(zs, dim=0))


class CPULivePolicyValueEnsemble:
    """Duck-typed BalatroPolicyValueNet CPU ensemble encoding states ONCE across K V3 checkpoints."""

    def __init__(self, models: Sequence[Any], lcb_mode: str = "prob", ucb_beta: float = 0.0) -> None:
        import numpy as np
        import torch
        import torch.nn.functional as F
        from balatro_ai.solver_v2 import features as v2_features
        from balatro_ai.solver_v3.policy_value_net import A_MAX, _MASK_NEG

        if not models:
            raise ValueError("CPULivePolicyValueEnsemble requires at least 1 model")
        self.models = list(models)
        self.lcb_mode = "logit" if str(lcb_mode).strip().lower() in ("logit", "l", "1") else "prob"
        self.ucb_beta = float(ucb_beta)
        self._np = np
        self._torch = torch
        self._F = F
        self._features = v2_features
        self._A_MAX = A_MAX
        self._MASK_NEG = _MASK_NEG
        self._val_ens = CPULiveEnsemble([m.value_net for m in self.models], lcb_mode=self.lcb_mode, ucb_beta=self.ucb_beta)

    def score_fast_batch(self, batch: Dict[str, Any]) -> Any:
        return self._val_ens.score_fast_batch(batch)

    def score_fast(self, states: Sequence[Any]) -> Any:
        return self._val_ens.score_fast(states)

    def score_full(self, states: Sequence[Tuple[Any, Any]]) -> Any:
        return self._val_ens.score_full(states)

    def score_policy_and_value(
        self,
        states: Sequence[Any],
        dec_ctxs: Any,
        act_ints: Any,
        act_nums: Any,
        combats: Optional[Sequence[Optional[Any]]] = None,
    ) -> Tuple[Any, ...]:
        np, torch, F = self._np, self._torch, self._F
        if not states:
            ea = np.zeros((0, self._A_MAX), dtype=np.float32)
            ev = np.zeros((0,), dtype=np.float32)
            return (ea, ea.copy(), ev, ev.copy(), ev.copy()) if combats is not None else (ea, ea.copy(), ev, ev.copy())

        raw_b = self._features.encode_owned_states_batch(states, combats)
        dev = self.models[0].temp_pol.device
        f_dt = self.models[0].ctx_proj[0].weight.dtype
        batch = {k: (v.to(device=dev, dtype=f_dt) if v.is_floating_point() else v.to(device=dev)) for k, v in raw_b.items()}
        dc_t = torch.as_tensor(dec_ctxs, dtype=f_dt, device=dev)
        ai_t = torch.as_tensor(act_ints, dtype=torch.long, device=dev)
        an_t = torch.as_tensor(act_nums, dtype=f_dt, device=dev)
        sf_t = batch["sim_feats"] if combats is not None else None
        legal = (ai_t[:, :, 15] & 1) != 0
        has_legal = legal.any(dim=-1, keepdim=True)
        safe_leg = torch.cat([legal[:, :1] | (~has_legal), legal[:, 1:]], dim=-1)

        with torch.inference_mode():
            outs = [m.forward_policy_value(batch, dc_t, ai_t, an_t, sim_feats=sf_t) for m in self.models]
            pl_kba = torch.stack([o["policy_logits"].float() for o in outs], dim=0)
            masked = torch.where(safe_leg.unsqueeze(0), pl_kba, torch.full_like(pl_kba, -1e9))
            mean_lp = F.log_softmax(masked, dim=-1).mean(dim=0)
            pl = torch.where(legal, mean_lp, torch.full_like(mean_lp, self._MASK_NEG))
            qp = torch.stack([o["q_prior"].float() for o in outs], dim=0).mean(dim=0)
            vf = self._val_ens._reduce(
                torch.stack(
                    [o["v_fast_logit"].float() / m.value_net.temp_fast.float().clamp(min=1e-3) for m, o in zip(self.models, outs)],
                    dim=0,
                )
            )
            vs = self._val_ens._reduce(
                torch.stack(
                    [o["v_shop_logit"].float() / m.value_net.temp_fast.float().clamp(min=1e-3) for m, o in zip(self.models, outs)],
                    dim=0,
                )
            )
            base = (
                pl.cpu().numpy().astype(np.float32, copy=False),
                qp.cpu().numpy().astype(np.float32, copy=False),
                vf,
                vs,
            )
            if combats is not None:
                vc = self._val_ens._reduce(
                    torch.stack(
                        [o["v_cond_logit"].float() / m.value_net.temp_full.float().clamp(min=1e-3) for m, o in zip(self.models, outs)],
                        dim=0,
                    )
                )
                return (*base, vc)
            return base


def _load_live_value_model(spec: str, device: str = "cpu") -> Any:
    """Load 1 BalatroValueNet or >=2 mixed checkpoints as CPULiveEnsemble (supports @[L|P]<beta>)."""
    from balatro_ai.solver_v2.value_model import load_value_model

    raw_paths, ucb_beta, lcb_mode = _parse_value_model_spec(spec)
    if not raw_paths:
        raise ValueError(f"Empty value model specification: {spec!r}")
    resolved = [_resolve_ckpt_path(p) for p in raw_paths]
    if len(resolved) == 1:
        model, _ = load_value_model(str(resolved[0]), device=device)
        return model
    models = [load_value_model(str(p), device=device)[0] for p in resolved]
    return CPULiveEnsemble(models, lcb_mode=lcb_mode, ucb_beta=ucb_beta)


def _load_live_v3_model(spec: str, device: str = "cpu") -> Any:
    """Load 1 BalatroPolicyValueNet or >=2 V3 checkpoints as CPULivePolicyValueEnsemble."""
    from balatro_ai.solver_v3.policy_value_net import load_policy_value_model

    raw_paths, ucb_beta, lcb_mode = _parse_value_model_spec(spec)
    if not raw_paths:
        raise ValueError(f"Empty value model specification: {spec!r}")
    resolved = [_resolve_ckpt_path(p) for p in raw_paths]
    if len(resolved) == 1:
        model, _ = load_policy_value_model(str(resolved[0]), device=device)
        return model
    models = [load_policy_value_model(str(p), device=device)[0] for p in resolved]
    return CPULivePolicyValueEnsemble(models, lcb_mode=lcb_mode, ucb_beta=ucb_beta)


def _load_live_v4_model(spec: str, device: str = "cpu") -> Any:
    """Load 1 or >=2 V4 checkpoints as CPULiveV4Ensemble (supports bare V4 checkpoint names & @[L|P]<beta>)."""
    from balatro_ai.solver_v4.gpu_server_v4 import CPULiveV4Ensemble

    raw_paths, ucb_beta, lcb_mode = _parse_value_model_spec(spec)
    if not raw_paths:
        raise ValueError(f"Empty value model specification: {spec!r}")
    resolved = [_resolve_ckpt_path(p) for p in raw_paths]
    return CPULiveV4Ensemble(
        [str(p) for p in resolved],
        device=device,
        ucb_beta=ucb_beta,
        lcb_mode=lcb_mode,
    )


def _check_or_write_meta(out_dir: Path, meta: Dict[str, Any], fresh: bool) -> None:
    meta_path = out_dir / "meta.json"
    if not fresh and meta_path.exists():
        prev = json.loads(meta_path.read_text(encoding="utf-8"))
        mismatches = {
            k: (prev.get(k), meta[k])
            for k in ("deck", "stake", "speed", "solver", "value_model", "counts")
            if prev.get(k) != meta[k]
        }
        if mismatches:
            raise ValueError(
                f"Existing meta.json in {out_dir} does not match current run config "
                f"(pass --fresh or use a new --out-dir): {mismatches}"
            )
        return
    _atomic_write_json(meta_path, meta)


def _make_game_value_model(
    base_model: Any,
    solver: str,
    n_sim_samples: int = 0,
    booster_draws: int = 0,
    reroll_draws: int = 0,
    mcts_sims: int = 96,
    mcts_m_root: int = 10,
    mcts_depth: int = 6,
    mcts_chance_draws: int = 12,
    pol_weight: float = 0.015,
    q_temp: float = 0.015,
    q_weight: float = 0.25,
    v_shop_leaf_weight: float = 0.50,
) -> Any:
    """Return base_model untouched for V1/default V2, or a fresh per-game V2/V3/V4 solver context."""
    if solver == "v4":
        from balatro_ai.solver_v2.value_model import BootstrapValueV0
        from balatro_ai.solver_v4.search_v4 import V4SolverContext

        vm = base_model if base_model is not None else BootstrapValueV0()
        kwargs_v4: Dict[str, Any] = {
            "model": vm,
            "eval_mode": True,
            "q_weight": float(q_weight),
            "pol_weight": float(pol_weight),
            "v_shop_leaf_weight": float(v_shop_leaf_weight),
            "q_temp": float(q_temp),
            "n_sim_samples": (
                int(n_sim_samples)
                if n_sim_samples > 0
                else (10 if os.environ.get("BALATRO_AI_FAST_SIM") == "1" else 16)
            ),
        }
        if booster_draws > 0:
            kwargs_v4["booster_draws"] = int(booster_draws)
        if reroll_draws > 0:
            kwargs_v4["reroll_draws"] = int(reroll_draws)
        return V4SolverContext(**kwargs_v4)
    if solver == "v3":
        from balatro_ai.solver_v2.value_model import BootstrapValueV0
        from balatro_ai.solver_v3.mcts_search import V3SolverContext

        vm = base_model if base_model is not None else BootstrapValueV0()
        kwargs_v3: Dict[str, Any] = {
            "model": vm,
            "eval_mode": True,
            "num_simulations": int(mcts_sims),
            "m_root": int(mcts_m_root),
            "max_depth": int(mcts_depth),
            "chance_draws": int(mcts_chance_draws),
            "pol_weight": float(pol_weight),
            "q_temp": float(q_temp),
            "n_sim_samples": (
                int(n_sim_samples)
                if n_sim_samples > 0
                else (10 if os.environ.get("BALATRO_AI_FAST_SIM") == "1" else 16)
            ),
        }
        if booster_draws > 0:
            kwargs_v3["booster_draws"] = int(booster_draws)
        if reroll_draws > 0:
            kwargs_v3["reroll_draws"] = int(reroll_draws)
        return V3SolverContext(**kwargs_v3)
    if solver != "v2" or (n_sim_samples <= 0 and booster_draws <= 0 and reroll_draws <= 0):
        return base_model
    from balatro_ai.solver_v2.search import V2SolverContext
    from balatro_ai.solver_v2.value_model import BootstrapValueV0

    vm = base_model if base_model is not None else BootstrapValueV0()
    kwargs: Dict[str, Any] = {
        "model": vm,
        "n_sim_samples": (
            int(n_sim_samples)
            if n_sim_samples > 0
            else (10 if os.environ.get("BALATRO_AI_FAST_SIM") == "1" else 16)
        ),
    }
    if booster_draws > 0:
        kwargs["booster_draws"] = int(booster_draws)
    if reroll_draws > 0:
        kwargs["reroll_draws"] = int(reroll_draws)
    return V2SolverContext(**kwargs)


def _worker_main(
    worker_id: int,
    port: int,
    games: int,
    deck: str,
    stake: int,
    speed: str,
    profile: int,
    out_dir_str: str,
    progress_file_str: str,
    solver: str = "v1",
    value_model_path: str = "",
    total_workers: int = 1,
    fresh: bool = False,
    preloaded_value_model: Any = None,
    n_sim_samples: int = 0,
    booster_draws: int = 0,
    reroll_draws: int = 0,
    mcts_sims: int = 96,
    mcts_m_root: int = 10,
    mcts_depth: int = 6,
    mcts_chance_draws: int = 12,
    pol_weight: float = 0.015,
    q_temp: float = 0.015,
    q_weight: float = 0.25,
    v_shop_leaf_weight: float = 0.50,
) -> Dict[str, Any]:
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    os.environ.setdefault("MKL_NUM_THREADS", "1")
    os.environ.setdefault("BALATRO_AI_FAST_SIM", "0")
    speed = _normalize_speed(speed)
    _set_below_normal()

    if str(REPO_ROOT) not in sys.path:
        sys.path.insert(0, str(REPO_ROOT))

    out_dir = Path(out_dir_str)
    out_dir.mkdir(parents=True, exist_ok=True)
    log_path = out_dir / f"worker_{worker_id}_port_{port}.log"
    res_path = out_dir / f"worker_{worker_id}_results.json"

    results: List[Dict[str, Any]] = []
    if fresh:
        if res_path.exists():
            res_path.unlink()
    elif res_path.exists():
        try:
            loaded = json.loads(res_path.read_text(encoding="utf-8"))
            if isinstance(loaded, list):
                results = loaded[:games]
        except (OSError, json.JSONDecodeError):
            results = []
    resumed_count = len(results)
    if resumed_count >= games:
        if games > 0:
            with log_path.open("a" if resumed_count > 0 else "w", encoding="utf-8", buffering=1) as log_fh:
                wins = sum(1 for r in results if r.get("won"))
                pct = 100.0 * wins / max(1, len(results))
                log_fh.write(
                    f"=== [Worker #{worker_id} RESUMED COMPLETE] {wins}/{len(results)} wins ({pct:.1f}%) ===\n"
                )
        return {
            "worker_id": worker_id,
            "port": port,
            "results": results,
            "bridge_errors": 0,
        }

    from balatro_ai.client import BalatroClient, BridgeError
    from balatro_ai.runner import run_one_game

    value_model = preloaded_value_model
    if value_model is None and solver == "v2" and value_model_path:
        import torch

        torch.set_num_threads(1)
        value_model = _load_live_value_model(value_model_path, device="cpu")
    elif value_model is None and solver == "v3" and value_model_path:
        import torch

        torch.set_num_threads(1)
        value_model = _load_live_v3_model(value_model_path, device="cpu")
    elif value_model is None and solver == "v4" and value_model_path:
        import torch

        torch.set_num_threads(1)
        value_model = _load_live_v4_model(value_model_path, device="cpu")

    bridge_errors = 0
    log_mode = "a" if (not fresh and resumed_count > 0) else "w"
    with log_path.open(log_mode, encoding="utf-8", buffering=1) as log_fh:
        def log(msg: str) -> None:
            log_fh.write(msg + "\n")
            log_fh.flush()

        if resumed_count > 0:
            log(f"[Worker #{worker_id} | Port {port}] Resuming from {resumed_count}/{games} completed games")

        with BalatroClient(port=port, timeout=20.0) as client:
            st = client.wait_ready(timeout=25.0)
            if st.profile != profile:
                prof_name = "AI_BOT" if profile == 3 else f"AI_BOT_{profile}"
                client.switch_profile(profile=profile, name=prof_name, unlock_all=True)

            game_idx = resumed_count
            while game_idx < games:
                game_idx += 1
                log(f"[Worker #{worker_id} | Port {port}] Starting game {game_idx}/{games} ({deck}, stake={stake}, speed={speed})...")
                rec: Dict[str, Any] | None = None
                for attempt in range(1, 4):
                    try:
                        game_vm = _make_game_value_model(
                            value_model,
                            solver=solver,
                            n_sim_samples=n_sim_samples,
                            booster_draws=booster_draws,
                            reroll_draws=reroll_draws,
                            mcts_sims=mcts_sims,
                            mcts_m_root=mcts_m_root,
                            mcts_depth=mcts_depth,
                            mcts_chance_draws=mcts_chance_draws,
                            pol_weight=pol_weight,
                            q_temp=q_temp,
                            q_weight=q_weight,
                            v_shop_leaf_weight=v_shop_leaf_weight,
                        )
                        rec = run_one_game(
                            client,
                            deck=deck,
                            stake=stake,
                            speed_mode=speed,
                            verbose=False,
                            solver=solver,
                            value_model=value_model if solver in ("v3", "v4") else game_vm,
                            solver_ctx=game_vm if solver in ("v3", "v4") else None,
                        )
                        break
                    except BridgeError as exc:
                        bridge_errors += 1
                        log(f"[Worker #{worker_id} | Port {port}] BridgeError on game {game_idx} attempt {attempt}: {exc}")
                        try:
                            client.connect(retries=10, retry_delay=0.5)
                            client.wait_ready(timeout=20.0)
                        except Exception as recon_exc:
                            log(f"[Worker #{worker_id} | Port {port}] Reconnect failed: {recon_exc}")
                            time.sleep(1.0)
                if rec is None:
                    log(f"[Worker #{worker_id} | Port {port}] FATAL: aborted game {game_idx} after 3 bridge errors")
                    break

                rec["worker_id"] = worker_id
                rec["port"] = port
                rec["game_index"] = game_idx

                if not rec["won"] and rec.get("trace_path"):
                    src_trace = Path(rec["trace_path"])
                    if src_trace.exists():
                        dst_trace = out_dir / src_trace.name
                        try:
                            shutil.copy2(src_trace, dst_trace)
                            rec["trace_file"] = str(dst_trace)
                        except OSError:
                            rec["trace_file"] = str(src_trace)

                results.append(rec)
                _atomic_write_json(res_path, results)

                if "mean_shop_ms" in rec and "p99_shop_ms" in rec:
                    mean_sms, p99_sms = float(rec["mean_shop_ms"]), float(rec["p99_shop_ms"])
                else:
                    mean_sms, p99_sms = _shop_ms_stats(rec.get("shop_ms") or [])

                status = "WIN" if rec["won"] else f"LOSS A{rec['ante']} R{rec['round']} {rec.get('death_blind', '?')} ({int(rec.get('death_chips', 0))}/{rec.get('death_needed', 0)})"
                log(
                    f"[Worker #{worker_id} | Port {port}] Finished {game_idx}/{games}: {status} | "
                    f"money=${rec.get('money', 0)} | elapsed={rec.get('elapsed_s', 0)}s | "
                    f"mean_shop_ms={mean_sms:.1f} p99_shop_ms={p99_sms:.1f} | Jokers={rec.get('jokers', [])}"
                )

                # Append lightweight progress event
                try:
                    with open(progress_file_str, "a", encoding="utf-8") as pfh:
                        pfh.write(json.dumps({
                            "worker_id": worker_id,
                            "game_index": game_idx,
                            "won": rec["won"],
                            "ante": rec["ante"],
                            "blind": rec.get("death_blind", "WIN"),
                            "elapsed_s": rec.get("elapsed_s", 0),
                            "mean_shop_ms": mean_sms,
                            "p99_shop_ms": p99_sms,
                        }) + "\n")
                except OSError:
                    pass

            wins = sum(1 for r in results if r["won"])
            pct = 100.0 * wins / max(1, len(results))
            log(f"=== [Worker #{worker_id} DONE] {wins}/{len(results)} wins ({pct:.1f}%) | bridge_errors={bridge_errors} ===")

    return {
        "worker_id": worker_id,
        "port": port,
        "results": results,
        "bridge_errors": bridge_errors,
    }


def _gpu_worker_entry(
    worker_id: int,
    port: int,
    games: int,
    deck: str,
    stake: int,
    speed: str,
    profile: int,
    out_dir_str: str,
    progress_file_str: str,
    solver: str,
    value_model_path: str,
    total_workers: int,
    fresh: bool,
    shm_name: str,
    wrk_conn: Any,
    max_batch: int,
    ucb_beta: float,
    lcb_mode: str,
    n_sim_samples: int,
    booster_draws: int,
    reroll_draws: int,
    res_q: Any,
    max_pv_batch: int = 64,
    mcts_sims: int = 96,
    mcts_m_root: int = 10,
    mcts_depth: int = 6,
    mcts_chance_draws: int = 12,
    pol_weight: float = 0.015,
    q_temp: float = 0.015,
    q_weight: float = 0.25,
    v_shop_leaf_weight: float = 0.50,
    max_pqv_batch: int = 128,
) -> None:
    """Spawned worker entrypoint for --gpu-server mode (0 MB GPU VRAM in worker)."""
    os.environ["CUDA_VISIBLE_DEVICES"] = "-1" if os.name == "nt" else ""
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    os.environ.setdefault("MKL_NUM_THREADS", "1")
    os.environ.setdefault("BALATRO_AI_FAST_SIM", "0")

    value_model = None
    wres: Optional[Dict[str, Any]] = None
    err_tb: Optional[str] = None
    try:
        if str(REPO_ROOT) not in sys.path:
            sys.path.insert(0, str(REPO_ROOT))
        if str(SCRIPTS_DIR) not in sys.path:
            sys.path.insert(0, str(SCRIPTS_DIR))

        import torch

        torch.set_num_threads(1)

        if solver == "v4":
            from balatro_ai.solver_v4.gpu_server_v4 import GPUWorkerProxyV4Model

            value_model = GPUWorkerProxyV4Model(
                shm_name=shm_name,
                conn=wrk_conn,
                max_batch=max_batch,
                max_pqv_batch=max_pqv_batch,
                ucb_beta=ucb_beta,
                lcb_mode=lcb_mode,
            )
        elif solver == "v3":
            from balatro_ai.solver_v3.gpu_server_v3 import GPUWorkerProxyPolicyValueModel

            value_model = GPUWorkerProxyPolicyValueModel(
                shm_name=shm_name,
                conn=wrk_conn,
                max_batch=max_batch,
                max_pv_batch=max_pv_batch,
                ucb_beta=ucb_beta,
                lcb_mode=lcb_mode,
            )
        else:
            from gpu_infer_server import GPUWorkerProxyModel

            value_model = GPUWorkerProxyModel(
                shm_name=shm_name,
                conn=wrk_conn,
                max_batch=max_batch,
                ucb_beta=ucb_beta,
                lcb_mode=lcb_mode,
            )
        wres = _worker_main(
            worker_id=worker_id,
            port=port,
            games=games,
            deck=deck,
            stake=stake,
            speed=speed,
            profile=profile,
            out_dir_str=out_dir_str,
            progress_file_str=progress_file_str,
            solver=solver,
            value_model_path=value_model_path,
            total_workers=total_workers,
            fresh=fresh,
            preloaded_value_model=value_model,
            n_sim_samples=n_sim_samples,
            booster_draws=booster_draws,
            reroll_draws=reroll_draws,
            mcts_sims=mcts_sims,
            mcts_m_root=mcts_m_root,
            mcts_depth=mcts_depth,
            mcts_chance_draws=mcts_chance_draws,
            pol_weight=pol_weight,
            q_temp=q_temp,
            q_weight=q_weight,
            v_shop_leaf_weight=v_shop_leaf_weight,
        )
    except BaseException:
        err_tb = traceback.format_exc()
    finally:
        if value_model is not None:
            try:
                value_model.close()
            except Exception:
                pass
        try:
            wrk_conn.close()
        except Exception:
            pass
    try:
        res_q.put((worker_id, wres, err_tb))
    except Exception:
        pass


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run parallel live Balatro benchmark across N windows.")
    parser.add_argument("--workers", type=int, default=8, help="Number of live Balatro worker windows")
    parser.add_argument("--base-port", type=int, default=12346, help="Base TCP port for worker #1")
    parser.add_argument("--games-per-worker", type=int, default=10, help="Unseeded games per worker")
    parser.add_argument(
        "--total-games",
        "--games",
        dest="total_games",
        type=int,
        default=0,
        help="Exact total games split across workers (overrides --games-per-worker when > 0)",
    )
    parser.add_argument("--fresh", action="store_true", help="Clear existing partial results in --out-dir and start fresh")
    parser.add_argument("--deck", type=str, default="b_yellow", help="Balatro deck key")
    parser.add_argument("--stake", type=int, default=3, help="Stake level (1=White, 2=Red, 3=Green, ..., 8=Gold)")
    parser.add_argument(
        "--speed",
        type=_valid_speed_arg,
        default="20x",
        help="Speed mode (e.g. 20x, 20, turbo, normal, instant)",
    )
    parser.add_argument("--profile", type=int, default=3, help="Balatro profile slot")
    parser.add_argument("--out-dir", type=str, required=True, help="Output directory for logs, traces, and summary JSON")
    parser.add_argument("--solver", choices=("v1", "v2", "v3", "v4"), default="v1", help="Macro solver backend (v1, v2, v3, or v4)")
    parser.add_argument("--value-model", type=str, default="", help="Optional V2/V3/V4 .pt checkpoint(s), comma-separated with optional @[L|P]<beta>")
    parser.add_argument("--gpu-server", action="store_true", help="Serve V2/V3/V4 model inference via a single RTX 4090 GPU server in master (0 MB worker VRAM)")
    parser.add_argument("--gpu-dtype", choices=("fp16", "fp32"), default="fp16", help="Inference dtype for --gpu-server (default: fp16)")
    parser.add_argument("--gpu-microbatch-ms", type=float, default=0.10, help="Microbatch wait window in ms for --gpu-server (default: 0.10)")
    parser.add_argument("--n-sim-samples", type=int, default=0, help="Optional V2/V3/V4 combat MC sample count override (0 = solver default)")
    parser.add_argument("--booster-draws", type=int, default=0, help="Optional V2/V3/V4 booster MC draw count override (0 = solver default)")
    parser.add_argument("--reroll-draws", type=int, default=0, help="Optional V2/V3/V4 shop reroll MC draw count override (0 = solver default)")
    parser.add_argument("--mcts-sims", type=int, default=96, help="V3 MCTS simulations per decision (default: 96)")
    parser.add_argument("--mcts-m-root", type=int, default=10, help="V3 Gumbel MCTS root candidate count (default: 10)")
    parser.add_argument("--mcts-depth", type=int, default=6, help="V3 MCTS max search depth (default: 6)")
    parser.add_argument("--mcts-chance-draws", type=int, default=12, help="V3 MCTS chance-node draws (default: 12)")
    parser.add_argument("--pol-weight", type=float, default=0.015, help="V3/V4 KL-regularized policy weight (default: 0.015)")
    parser.add_argument("--q-temp", type=float, default=0.015, help="V3/V4 softmax Q temperature (default: 0.015)")
    parser.add_argument("--q-weight", type=float, default=0.25, help="V4 Dueling Q_theta blend weight (default: 0.25)")
    parser.add_argument("--v-shop-leaf-weight", type=float, default=0.50, help="V4 V_shop leaf blending weight (default: 0.50)")
    return parser


def main() -> int:
    parser = _build_parser()
    args = parser.parse_args()

    if args.workers <= 0:
        parser.error("--workers must be >= 1")
    if args.total_games < 0:
        parser.error("--total-games/--games must be >= 0")
    if args.gpu_microbatch_ms < 0.0:
        parser.error("--gpu-microbatch-ms must be >= 0")
    if args.n_sim_samples < 0:
        parser.error("--n-sim-samples must be >= 0")
    if args.booster_draws < 0:
        parser.error("--booster-draws must be >= 0")
    if args.reroll_draws < 0:
        parser.error("--reroll-draws must be >= 0")
    if args.mcts_sims <= 0:
        parser.error("--mcts-sims must be >= 1")
    if args.mcts_m_root <= 0:
        parser.error("--mcts-m-root must be >= 1")
    if args.mcts_depth <= 0:
        parser.error("--mcts-depth must be >= 1")
    if args.mcts_chance_draws <= 0:
        parser.error("--mcts-chance-draws must be >= 1")
    if args.pol_weight < 0.0:
        parser.error("--pol-weight must be >= 0")
    if args.q_temp <= 0.0:
        parser.error("--q-temp must be > 0")
    if args.q_weight < 0.0:
        parser.error("--q-weight must be >= 0")
    if not (0.0 <= args.v_shop_leaf_weight <= 1.0):
        parser.error("--v-shop-leaf-weight must be in [0, 1]")

    resolved_paths: List[Path] = []
    ucb_beta: float = 0.0
    lcb_mode: str = "prob"
    if args.gpu_server:
        if args.solver not in ("v2", "v3", "v4"):
            parser.error("--gpu-server requires --solver v2, v3, or v4")
        if not args.value_model.strip():
            parser.error("--gpu-server requires a non-empty --value-model")
        raw_paths, ucb_beta, lcb_mode = _parse_value_model_spec(args.value_model)
        if not raw_paths:
            parser.error(f"Empty --value-model specification: {args.value_model!r}")
        import torch

        if not (torch.cuda.is_available() and torch.cuda.device_count() > 0):
            parser.error("--gpu-server requires CUDA, but no CUDA device is available")
        resolved_paths = [_resolve_ckpt_path(p) for p in raw_paths]
        missing = [str(p) for p in resolved_paths if not p.exists()]
        if missing:
            parser.error(f"--gpu-server checkpoint(s) not found: {missing}")

    _set_below_normal()

    if args.total_games > 0:
        q, r = divmod(args.total_games, args.workers)
        counts = [q + (1 if i < r else 0) for i in range(args.workers)]
    else:
        counts = [args.games_per_worker] * args.workers
    target_total = sum(counts)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    progress_file = out_dir / "progress.jsonl"
    runs_done_marker = out_dir / ".runs_jsonl_done"
    if args.fresh:
        for p in (progress_file, runs_done_marker):
            if p.exists():
                p.unlink()
        for rp in out_dir.glob("worker_*_results.json"):
            rp.unlink()

    meta = {
        "deck": args.deck,
        "stake": args.stake,
        "speed": args.speed,
        "solver": args.solver,
        "value_model": args.value_model,
        "counts": counts,
    }
    _check_or_write_meta(out_dir, meta, fresh=args.fresh)

    t0 = time.time()
    all_results: List[Dict[str, Any]] = []
    total_bridge_errors = 0
    srv_stats: Optional[Dict[str, Any]] = None

    counts_desc = (
        f"{args.workers}x{args.games_per_worker}={target_total}"
        if args.total_games <= 0
        else f"total={target_total} split={counts}"
    )
    gpu_desc = (
        f" | gpu_server=True dtype={args.gpu_dtype} microbatch_ms={args.gpu_microbatch_ms}"
        if args.gpu_server
        else ""
    )
    mc_desc = (
        f" | mc=({args.n_sim_samples},{args.booster_draws},{args.reroll_draws})"
        if (args.n_sim_samples > 0 or args.booster_draws > 0 or args.reroll_draws > 0)
        else ""
    )
    mcts_desc = (
        f" | mcts=(sims={args.mcts_sims},m={args.mcts_m_root},d={args.mcts_depth},cd={args.mcts_chance_draws},pw={args.pol_weight},qt={args.q_temp})"
        if args.solver == "v3"
        else ""
    )
    v4_desc = (
        f" | v4=(qw={args.q_weight},pw={args.pol_weight},vslw={args.v_shop_leaf_weight},qt={args.q_temp})"
        if args.solver == "v4"
        else ""
    )
    print(
        f"[BENCH] Starting {counts_desc} live games | deck={args.deck} stake={args.stake} "
        f"speed={args.speed} solver={args.solver}{gpu_desc}{mc_desc}{mcts_desc}{v4_desc} | fresh={args.fresh} | out={out_dir}",
        flush=True,
    )

    def _record_worker_result(wres: Dict[str, Any]) -> None:
        nonlocal total_bridge_errors
        all_results.extend(wres["results"])
        total_bridge_errors += wres["bridge_errors"]
        wwins = sum(1 for r in wres["results"] if r["won"])
        tot_done = len(all_results)
        tot_wins = sum(1 for r in all_results if r["won"])
        print(
            f"[WORKER DONE] Worker #{wres['worker_id']} (port {wres['port']}): "
            f"{wwins}/{len(wres['results'])} wins | Cumulative: {tot_wins}/{tot_done} "
            f"({100.0 * tot_wins / max(1, tot_done):.1f}%) | bridge_errors={wres['bridge_errors']}",
            flush=True,
        )

    active_ports = [args.base_port + wid - 1 for wid in range(1, args.workers + 1)]
    if not args.gpu_server:
        has_mc_overrides = args.n_sim_samples > 0 or args.booster_draws > 0 or args.reroll_draws > 0
        extra_worker_kwargs: Dict[str, Any] = {}
        if has_mc_overrides:
            extra_worker_kwargs.update(
                {
                    "n_sim_samples": args.n_sim_samples,
                    "booster_draws": args.booster_draws,
                    "reroll_draws": args.reroll_draws,
                }
            )
        if args.solver == "v3":
            extra_worker_kwargs.update(
                {
                    "mcts_sims": args.mcts_sims,
                    "mcts_m_root": args.mcts_m_root,
                    "mcts_depth": args.mcts_depth,
                    "mcts_chance_draws": args.mcts_chance_draws,
                    "pol_weight": args.pol_weight,
                    "q_temp": args.q_temp,
                }
            )
        elif args.solver == "v4":
            extra_worker_kwargs.update(
                {
                    "pol_weight": args.pol_weight,
                    "q_temp": args.q_temp,
                    "q_weight": args.q_weight,
                    "v_shop_leaf_weight": args.v_shop_leaf_weight,
                }
            )
        with ProcessPoolExecutor(max_workers=args.workers) as ex:
            futs = [
                ex.submit(
                    _worker_main,
                    wid,
                    active_ports[wid - 1],
                    counts[wid - 1],
                    args.deck,
                    args.stake,
                    args.speed,
                    args.profile,
                    str(out_dir),
                    str(progress_file),
                    args.solver,
                    args.value_model,
                    args.workers,
                    args.fresh,
                    **extra_worker_kwargs,
                )
                for wid in range(1, args.workers + 1)
            ]
            for fut in as_completed(futs):
                _record_worker_result(fut.result())
    else:
        max_batch = 512
        max_pv_batch = 64
        max_pqv_batch = 128
        if args.solver == "v4":
            from balatro_ai.solver_v4.gpu_server_v4 import RTX4090V4Server

            srv: Any = RTX4090V4Server(
                ckpt_paths=[str(p) for p in resolved_paths],
                n_workers=len(active_ports),
                max_batch=max_batch,
                max_pqv_batch=max_pqv_batch,
                dtype=args.gpu_dtype,
                microbatch_ms=args.gpu_microbatch_ms,
            )
        elif args.solver == "v3":
            from balatro_ai.solver_v3.gpu_server_v3 import RTX4090PolicyValueServer

            srv = RTX4090PolicyValueServer(
                ckpt_paths=[str(p) for p in resolved_paths],
                n_workers=len(active_ports),
                max_batch=max_batch,
                max_pv_batch=max_pv_batch,
                dtype=args.gpu_dtype,
                microbatch_ms=args.gpu_microbatch_ms,
            )
        else:
            if str(SCRIPTS_DIR) not in sys.path:
                sys.path.insert(0, str(SCRIPTS_DIR))
            from gpu_infer_server import RTX4090InferenceServer

            srv = RTX4090InferenceServer(
                model_paths=[str(p) for p in resolved_paths],
                n_workers=len(active_ports),
                max_batch=max_batch,
                dtype=args.gpu_dtype,
                microbatch_ms=args.gpu_microbatch_ms,
            )
        unstarted_conns: List[Any] = [c_wrk for _, c_wrk in srv.worker_endpoints]
        procs: List[Tuple[int, Any]] = []
        res_q: Any = None
        done_wids: set[int] = set()
        try:
            srv.start()
            ctx = mp.get_context("spawn")
            res_q = ctx.Queue()
            for idx, wid in enumerate(range(1, args.workers + 1)):
                shm_name, wrk_conn = srv.worker_endpoints[idx]
                p = ctx.Process(
                    target=_gpu_worker_entry,
                    args=(
                        wid,
                        active_ports[idx],
                        counts[idx],
                        args.deck,
                        args.stake,
                        args.speed,
                        args.profile,
                        str(out_dir),
                        str(progress_file),
                        args.solver,
                        args.value_model,
                        args.workers,
                        args.fresh,
                        shm_name,
                        wrk_conn,
                        max_batch,
                        ucb_beta,
                        lcb_mode,
                        args.n_sim_samples,
                        args.booster_draws,
                        args.reroll_draws,
                        res_q,
                        max_pv_batch,
                        args.mcts_sims,
                        args.mcts_m_root,
                        args.mcts_depth,
                        args.mcts_chance_draws,
                        args.pol_weight,
                        args.q_temp,
                        args.q_weight,
                        args.v_shop_leaf_weight,
                        max_pqv_batch,
                    ),
                )
                p.start()
                procs.append((wid, p))
                wrk_conn.close()
                unstarted_conns[idx] = None

            while len(done_wids) < args.workers:
                try:
                    wid, wres, err_tb = res_q.get(timeout=2.0)
                except queue.Empty:
                    srv_err = getattr(srv, "_runtime_err", None) if srv is not None else None
                    if srv_err is not None:
                        raise RuntimeError(
                            f"GPU inference server crashed: {srv_err!r}"
                        ) from srv_err
                    if srv is not None and srv._thread is not None and not srv._thread.is_alive():
                        try:
                            wid, wres, err_tb = res_q.get(timeout=0.5)
                        except queue.Empty:
                            srv_err = getattr(srv, "_runtime_err", None)
                            if srv_err is not None:
                                raise RuntimeError(
                                    f"GPU inference server crashed: {srv_err!r}"
                                ) from srv_err
                            raise RuntimeError(
                                "GPU inference server thread exited unexpectedly while workers are still active"
                            )
                    else:
                        dead = [(w, p.exitcode) for w, p in procs if w not in done_wids and not p.is_alive()]
                        if dead:
                            try:
                                wid, wres, err_tb = res_q.get(timeout=0.5)
                            except queue.Empty:
                                raise RuntimeError(
                                    f"GPU worker(s) exited without reporting result: {dict(dead)}"
                                )
                        else:
                            continue
                done_wids.add(wid)
                if err_tb is not None or wres is None:
                    srv_err = getattr(srv, "_runtime_err", None) if srv is not None else None
                    if srv_err is not None:
                        raise RuntimeError(
                            f"GPU inference server crashed ({srv_err!r}); GPU worker #{wid} failed:\n{err_tb or 'missing result'}"
                        ) from srv_err
                    raise RuntimeError(f"GPU worker #{wid} failed:\n{err_tb or 'missing result'}")
                _record_worker_result(wres)

            for _, p in procs:
                p.join()
        except BaseException:
            for _, p in procs:
                if p.is_alive():
                    try:
                        p.terminate()
                    except Exception:
                        pass
            for _, p in procs:
                try:
                    p.join(timeout=5.0)
                except Exception:
                    pass
            raise
        finally:
            for c in unstarted_conns:
                if c is not None:
                    try:
                        c.close()
                    except Exception:
                        pass
            if res_q is not None:
                try:
                    res_q.close()
                    res_q.cancel_join_thread()
                except Exception:
                    pass
            srv.stop()
            srv_stats = dict(srv.stats)

    all_results.sort(key=lambda r: (int(r.get("worker_id", 0)), int(r.get("game_index", 0))))
    wall_s = round(time.time() - t0, 1)

    total = len(all_results)
    # Guard global runs.jsonl append with .runs_jsonl_done so resumes never duplicate entries
    if total > 0 and total >= target_total and not runs_done_marker.exists():
        runs_jsonl = REPO_ROOT / "balatro_ai" / "logs" / "runs.jsonl"
        runs_jsonl.parent.mkdir(parents=True, exist_ok=True)
        with runs_jsonl.open("a", encoding="utf-8") as fh:
            for r in all_results:
                fh.write(json.dumps(r, ensure_ascii=False) + "\n")
        runs_done_marker.write_text(f"{total}\n", encoding="utf-8")
    elif total < target_total:
        print(
            f"[BENCH WARN] Incomplete run ({total}/{target_total}); skipped global runs.jsonl append. "
            f"Re-run the same command (without --fresh) to auto-resume.",
            flush=True,
        )

    wins = sum(1 for r in all_results if r["won"])
    losses = total - wins
    win_rate = round(100.0 * wins / max(1, total), 2)
    ci_lo, ci_hi = _wilson_ci95(wins, total)
    avg_ante = round(sum(r["ante"] for r in all_results) / max(1, total), 2)
    win_moneys = [r["money"] for r in all_results if r["won"]]
    avg_win_money = round(sum(win_moneys) / max(1, len(win_moneys)), 1)
    max_win_money = max(win_moneys) if win_moneys else 0
    mean_shop_ms, p99_shop_ms = _shop_ms_stats([ms for r in all_results for ms in (r.get("shop_ms") or [])])

    loss_details = []
    death_by_ante: Dict[str, int] = {}
    death_by_blind: Dict[str, int] = {}
    for r in all_results:
        if not r["won"]:
            a_key = f"A{r['ante']}"
            death_by_ante[a_key] = death_by_ante.get(a_key, 0) + 1
            b_key = str(r.get("death_blind", "Unknown"))
            death_by_blind[b_key] = death_by_blind.get(b_key, 0) + 1
            loss_details.append({
                "worker": r.get("worker_id"),
                "game": r.get("game_index"),
                "ante": r["ante"],
                "round": r["round"],
                "blind": b_key,
                "chips": r.get("death_chips", 0),
                "needed": r.get("death_needed", 0),
                "money": r.get("money", 0),
                "jokers": r.get("jokers", []),
                "trace_file": r.get("trace_file") or r.get("trace_path", ""),
            })

    gpu_stats_summary: Optional[Dict[str, Any]] = None
    if args.gpu_server and srv_stats is not None:
        g_batches = int(srv_stats.get("batches", 0))
        g_states = int(srv_stats.get("states", 0))
        g_gpu_s = round(float(srv_stats.get("gpu_s", 0.0)), 3)
        gpu_stats_summary = {
            "batches": g_batches,
            "states": g_states,
            "avg_batch": round(g_states / max(1, g_batches), 2) if g_batches > 0 else 0.0,
            "gpu_s": g_gpu_s,
            "microbatch_ms": float(args.gpu_microbatch_ms),
            **(
                {
                    "pv_batches": int(srv_stats.get("pv_batches", 0)),
                    "pv_states": int(srv_stats.get("pv_states", 0)),
                    "pv_gpu_s": round(float(srv_stats.get("pv_gpu_s", 0.0)), 3),
                }
                if "pv_batches" in srv_stats
                else {}
            ),
            **(
                {
                    "pqv_batches": int(srv_stats.get("pqv_batches", 0)),
                    "pqv_states": int(srv_stats.get("pqv_states", 0)),
                    "pqv_gpu_s": round(float(srv_stats.get("pqv_gpu_s", 0.0)), 3),
                }
                if "pqv_batches" in srv_stats
                else {}
            ),
        }

    summary = {
        "deck": args.deck,
        "stake": args.stake,
        "speed": args.speed,
        "solver": args.solver,
        "value_model": args.value_model,
        "gpu_server": bool(args.gpu_server),
        "gpu_dtype": args.gpu_dtype if args.gpu_server else None,
        "gpu_server_stats": gpu_stats_summary,
        **(
            {
                "mcts_config": {
                    "num_simulations": args.mcts_sims,
                    "m_root": args.mcts_m_root,
                    "max_depth": args.mcts_depth,
                    "chance_draws": args.mcts_chance_draws,
                    "pol_weight": args.pol_weight,
                    "q_temp": args.q_temp,
                }
            }
            if args.solver == "v3"
            else {}
        ),
        **(
            {
                "v4_config": {
                    "q_weight": args.q_weight,
                    "pol_weight": args.pol_weight,
                    "v_shop_leaf_weight": args.v_shop_leaf_weight,
                    "q_temp": args.q_temp,
                }
            }
            if args.solver == "v4"
            else {}
        ),
        **(
            {
                "mc_overrides": {
                    "n_sim_samples": args.n_sim_samples,
                    "booster_draws": args.booster_draws,
                    "reroll_draws": args.reroll_draws,
                }
            }
            if (args.n_sim_samples > 0 or args.booster_draws > 0 or args.reroll_draws > 0)
            else {}
        ),
        "total_games": total,
        "wins": wins,
        "losses": losses,
        "win_rate_pct": win_rate,
        "wilson_ci95_pct": [round(ci_lo, 2), round(ci_hi, 2)],
        "avg_ante": avg_ante,
        "avg_win_ending_money": avg_win_money,
        "max_win_ending_money": max_win_money,
        "mean_shop_ms": mean_shop_ms,
        "p99_shop_ms": p99_shop_ms,
        "wall_seconds": wall_s,
        "bridge_errors": total_bridge_errors,
        "death_by_ante": dict(sorted(death_by_ante.items())),
        "death_by_blind": dict(sorted(death_by_blind.items(), key=lambda kv: -kv[1])),
        "loss_details": loss_details,
    }
    summary_path = out_dir / f"summary_{total}_runs.json"
    _atomic_write_json(summary_path, summary)

    gpu_summary_line = (
        f"GPU Server ({args.gpu_dtype}): batches={gpu_stats_summary['batches']} "
        f"states={gpu_stats_summary['states']} avg_batch={gpu_stats_summary['avg_batch']} "
        f"gpu_s={gpu_stats_summary['gpu_s']}s\n"
        if gpu_stats_summary is not None
        else ""
    )
    print(
        f"\n=== LIVE BENCHMARK SUMMARY ({args.deck}, Stake {args.stake}, {args.speed}, solver={args.solver}) ===\n"
        f"Wins: {wins}/{total} ({win_rate:.2f}%, 95% CI [{ci_lo:.2f}%, {ci_hi:.2f}%]) | Avg Ante: {avg_ante} | "
        f"Shop ms mean={mean_shop_ms:.1f} p99={p99_shop_ms:.1f} | Wall: {wall_s}s | BridgeErrors: {total_bridge_errors}\n"
        f"{gpu_summary_line}"
        f"Deaths by Ante: {summary['death_by_ante']}\n"
        f"Deaths by Blind: {summary['death_by_blind']}\n"
        f"Summary saved: {summary_path}",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
