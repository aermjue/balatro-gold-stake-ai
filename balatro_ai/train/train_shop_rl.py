"""Behavioral Cloning warm-start + Free-Action-Space PPO trainer for `BalatroShopTransformer`.

Adapted from `shijc25/balatrobot`'s Attention Shop PPO architecture, running against
our Gold Stake `FreeShopEnv` (accurate `scorer.py` + `hand_solver`, zero heuristic shop bans).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import multiprocessing
import os
import tempfile
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.distributions import Categorical

from balatro_ai.client import BalatroClient, BridgeError
from balatro_ai.solver.shop_solver import solve_shop
from balatro_ai.train.free_shop_env import FreeShopEnv
from balatro_ai.train.shop_transformer import (
    ACT_BUY_BASE,
    ACT_BUY_USE_BASE,
    ACT_SELL_BASE,
    MAX_OWNED_JOKERS,
    MAX_SHOP_ITEMS,
    TOKENIZER_VERSION,
    BalatroShopTransformer,
    ShopStateTokenizer,
    collate_obs,
    save_shop_policy,
)


_WORKER_CACHE: Dict[str, Any] = {}


def parse_live_ports(spec: str) -> List[int]:
    """Parse '--live-ports' specification like '12346-12353' or '12346,12347'."""
    s = (spec or "").strip()
    if not s:
        return []
    ports: List[int] = []
    for part in s.split(","):
        p = part.strip()
        if not p:
            continue
        if "-" in p:
            lo_s, hi_s = p.split("-", 1)
            lo, hi = int(lo_s.strip()), int(hi_s.strip())
            if hi < lo:
                lo, hi = hi, lo
            ports.extend(range(lo, hi + 1))
        else:
            ports.append(int(p))
    seen: set[int] = set()
    out: List[int] = []
    for port in ports:
        if port not in seen:
            seen.add(port)
            out.append(port)
    return out


def _live_balatro_seed(raw_seed: Optional[str], deterministic: bool) -> Optional[str]:
    """Use genuine unseeded RNG for training rollouts and 8-char alphanumeric seeds for deterministic VAL."""
    if not raw_seed or not deterministic:
        return None
    cleaned = "".join(ch for ch in raw_seed.upper() if ch.isalnum())
    if 1 <= len(cleaned) <= 8:
        return cleaned
    return hashlib.blake2b(raw_seed.encode("utf-8"), digest_size=4).hexdigest().upper()[:8]


def _init_live_worker(port_queue: Any, live_speed: str) -> None:
    """Bind each spawned worker process 1-to-1 to an exclusive Balatro.exe TCP port."""
    torch.set_num_threads(1)
    my_port = int(port_queue.get(timeout=20.0))
    _WORKER_CACHE["live_port"] = my_port
    _WORKER_CACHE["live_speed"] = str(live_speed or "20x")
    _WORKER_CACHE["live_client"] = BalatroClient(port=my_port, timeout=45.0)


def _make_worker_env(deck: str, stake: int, rl_fast: bool = False) -> Tuple[FreeShopEnv, bool]:
    live_port = _WORKER_CACHE.get("live_port")
    if live_port is not None:
        cli = _WORKER_CACHE.get("live_client")
        if cli is None:
            cli = BalatroClient(port=int(live_port), timeout=45.0)
            _WORKER_CACHE["live_client"] = cli
        spd = str(_WORKER_CACHE.get("live_speed", "20x"))
        return (
            FreeShopEnv(
                deck=deck,
                stake=stake,
                fast_sim=True,
                rl_fast=rl_fast,
                live_port=int(live_port),
                live_client=cli,
                live_speed=spd,
            ),
            True,
        )
    return FreeShopEnv(deck=deck, stake=stake, fast_sim=True, rl_fast=rl_fast), False


def _load_worker_model(
    weights_ref: Union[str, Dict[str, Any]],
    d_model: int,
    nhead: int,
    dim_ff: int,
    n_layers: int,
) -> BalatroShopTransformer:
    if isinstance(weights_ref, str):
        cached = _WORKER_CACHE.get("entry")
        if cached is not None and cached[0] == weights_ref:
            return cached[1]
        torch.set_num_threads(1)
        sd = torch.load(weights_ref, map_location="cpu", weights_only=False)
        model = BalatroShopTransformer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=dim_ff,
            num_layers=n_layers,
        )
        model.load_state_dict(sd)
        model.eval()
        _WORKER_CACHE["entry"] = (weights_ref, model)
        return model

    model = BalatroShopTransformer(
        d_model=d_model,
        nhead=nhead,
        dim_feedforward=dim_ff,
        num_layers=n_layers,
    )
    model.load_state_dict(weights_ref)
    model.eval()
    return model


def _bc_episode_worker(
    args: Union[Tuple[str, int, str], Tuple[str, int, str, float]]
) -> Tuple[List[Dict[str, np.ndarray]], List[int], List[int], List[float], Dict[str, Any]]:
    if len(args) == 4:
        deck, stake, seed, gamma = args
    else:
        deck, stake, seed = args
        gamma = 0.995
    env, is_live = _make_worker_env(deck=deck, stake=stake, rl_fast=False)
    with env._sim_env_scope():
        eff_seed = _live_balatro_seed(seed, deterministic=False) if is_live else seed
        obs, done, info = env.reset(seed=eff_seed)
        ep_obs: List[Dict[str, np.ndarray]] = []
        ep_act: List[int] = []
        ep_swap: List[int] = []
        ep_rew: List[float] = []
        ep_is_nr: List[bool] = []

        while not done and obs is not None and env.state is not None:
            tdec = solve_shop(env.state, shop_actions_taken=env.shop_actions_taken)
            a_idx, swap_slot = ShopStateTokenizer.decision_to_action_and_swap(env.state, tdec)
            if not bool(obs["legal_mask"][a_idx]):
                a_idx, swap_slot = 0, -1
            ep_obs.append(obs)
            ep_act.append(int(a_idx))
            ep_swap.append(int(swap_slot))
            obs, rew, done, info = env.step(a_idx, swap_sell_slot=swap_slot)
            ep_rew.append(float(rew))
            ep_is_nr.append(bool(info.get("is_next_round", a_idx == 0)))

    if ep_rew:
        gammas = [gamma if nr else 1.0 for nr in ep_is_nr]
        lams = [1.0] * len(ep_rew)
        _, ep_ret_arr = compute_gae(ep_rew, [0.0] * len(ep_rew), gamma=gamma, lam=1.0, gammas=gammas, lams=lams)
        ep_ret = [float(x) for x in ep_ret_arr]
    else:
        ep_ret = []
    return ep_obs, ep_act, ep_swap, ep_ret, info


def _tempered_masked_logits(raw_logits: torch.Tensor, mask: torch.Tensor, temp: float) -> torch.Tensor:
    eff_t = max(0.2, float(temp))
    scaled = raw_logits if abs(eff_t - 1.0) <= 1e-6 else (raw_logits / eff_t)
    return scaled.masked_fill(~mask.bool(), -1e9)


def _ppo_episode_worker(
    args: Union[
        Tuple[str, int, str, Union[str, Dict[str, Any]], int, int, int, int, bool],
        Tuple[str, int, str, Union[str, Dict[str, Any]], int, int, int, int, bool, bool],
        Tuple[str, int, str, Union[str, Dict[str, Any]], int, int, int, int, bool, bool, float],
    ]
) -> Tuple[List[Dict[str, np.ndarray]], List[int], List[int], List[float], List[float], List[float], List[bool], Dict[str, Any]]:
    if len(args) == 11:
        deck, stake, seed, weights_ref, d_model, nhead, dim_ff, n_layers, deterministic, rl_fast, rollout_temp = args
    elif len(args) == 10:
        deck, stake, seed, weights_ref, d_model, nhead, dim_ff, n_layers, deterministic, rl_fast = args
        rollout_temp = 1.0
    else:
        deck, stake, seed, weights_ref, d_model, nhead, dim_ff, n_layers, deterministic = args
        rl_fast = False
        rollout_temp = 1.0
    model = _load_worker_model(weights_ref, d_model, nhead, dim_ff, n_layers)

    env, is_live = _make_worker_env(deck=deck, stake=stake, rl_fast=rl_fast)
    eff_seed = _live_balatro_seed(seed, deterministic=bool(deterministic)) if is_live else seed
    obs, done, info = env.reset(seed=eff_seed)

    ep_obs: List[Dict[str, np.ndarray]] = []
    ep_acts: List[int] = []
    ep_swaps: List[int] = []
    ep_logps: List[float] = []
    ep_vals: List[float] = []
    ep_rews: List[float] = []
    ep_is_nr: List[bool] = []
    swap_cnt = 0

    while not done and obs is not None:
        batch = collate_obs([obs], device="cpu")
        with torch.no_grad():
            logits, swap_logits, val = model.forward_policy(batch)
            eff_temp = max(0.2, float(rollout_temp))
            if deterministic:
                dist = Categorical(logits=logits[0])
                a_t = torch.argmax(logits[0])
            else:
                t_logits = _tempered_masked_logits(logits[0], batch["legal_mask"][0], eff_temp)
                dist = Categorical(logits=t_logits)
                a_t = dist.sample()
            a_idx = int(a_t.item())
            logp = float(dist.log_prob(a_t).item())
            swap_sell_slot = -1
            if ACT_BUY_BASE <= a_idx < ACT_BUY_USE_BASE:
                shop_slot = a_idx - ACT_BUY_BASE
                sw_mask = obs["swap_sell_masks"][shop_slot]
                if sw_mask.any():
                    sw_mask_t = torch.from_numpy(sw_mask).to(logits.device)
                    if deterministic:
                        v_logits = swap_logits[0, shop_slot].masked_fill(~sw_mask_t.bool(), -1e9)
                        v_dist = Categorical(logits=v_logits)
                        v_t = torch.argmax(v_logits)
                    else:
                        v_logits = _tempered_masked_logits(swap_logits[0, shop_slot], sw_mask_t, eff_temp)
                        v_dist = Categorical(logits=v_logits)
                        v_t = v_dist.sample()
                    swap_sell_slot = int(v_t.item())
                    logp += float(v_dist.log_prob(v_t).item())
                    swap_cnt += 1
            v = float(val[0].item())

        next_obs, rew, done, info = env.step(a_idx, swap_sell_slot=swap_sell_slot)
        ep_obs.append(obs)
        ep_acts.append(a_idx)
        ep_swaps.append(swap_sell_slot)
        ep_logps.append(logp)
        ep_vals.append(v)
        ep_rews.append(float(rew))
        ep_is_nr.append(bool(info.get("is_next_round", a_idx == 0)))
        obs = next_obs

    info["swaps"] = int(swap_cnt)
    info["steps"] = int(len(ep_acts))
    return ep_obs, ep_acts, ep_swaps, ep_logps, ep_vals, ep_rews, ep_is_nr, info


def _summarize_infos(infos: Sequence[Dict[str, Any]]) -> Dict[str, float]:
    n = max(1, len(infos))
    wins = sum(1 for r in infos if r.get("won"))
    avg_a = sum(float(r.get("ante", 1)) for r in infos) / n
    a5p = sum(1 for r in infos if int(r.get("ante", 1)) >= 5)
    a6p = sum(1 for r in infos if int(r.get("ante", 1)) >= 6)
    a13 = sum(1 for r in infos if not r.get("won") and int(r.get("ante", 1)) <= 3)
    dead_rich = sum(1 for r in infos if not r.get("won") and int(r.get("money", 0)) >= 17)
    wr = wins / n
    a5r = a5p / n
    a6r = a6p / n
    fitness = wr + 0.04 * avg_a + 0.15 * a6r
    return {
        "wins": float(wins),
        "games": float(len(infos)),
        "win_rate": wr,
        "avg_ante": avg_a,
        "a5_plus": float(a5p),
        "a5_plus_rate": a5r,
        "a6_plus": float(a6p),
        "a6_plus_rate": a6r,
        "a1_3_early_deaths": float(a13),
        "dead_with_17plus": float(dead_rich),
        "fitness": fitness,
    }


def evaluate_shop_policy(
    model: BalatroShopTransformer,
    deck: str = "b_yellow",
    stake: int = 8,
    val_games: int = 20,
    seed_prefix: str = "RL_VAL",
    workers: int = 1,
    pool: Optional[ProcessPoolExecutor] = None,
    weights_path: Optional[str] = None,
) -> Dict[str, float]:
    weights_ref: Union[str, Dict[str, Any]]
    if weights_path is not None:
        weights_ref = weights_path
    else:
        weights_ref = {k: v.detach().cpu() for k, v in model.state_dict().items()}
    tasks = [
        (
            deck,
            stake,
            f"{seed_prefix}_{deck}_{i:04d}",
            weights_ref,
            model.d_model,
            model.nhead,
            model.dim_feedforward,
            model.num_layers,
            True,
            False,
        )
        for i in range(val_games)
    ]
    if pool is not None:
        res = list(pool.map(_ppo_episode_worker, tasks))
    elif workers <= 1:
        res = [_ppo_episode_worker(t) for t in tasks]
    else:
        with ProcessPoolExecutor(
            max_workers=workers,
            mp_context=multiprocessing.get_context("spawn"),
        ) as ex:
            res = list(ex.map(_ppo_episode_worker, tasks))
    infos = [r[-1] for r in res]
    return _summarize_infos(infos)


def _normalize_advantages_by_stake(adv_arr: np.ndarray, step_stakes: Sequence[int]) -> np.ndarray:
    """Normalize PPO advantages globally or separately per stake when multiple stakes are mixed."""
    out = np.asarray(adv_arr, dtype=np.float32).copy()
    if len(out) <= 1:
        return out
    glob = (out - out.mean()) / (out.std() + 1e-6)
    if len(step_stakes) != len(out):
        return glob.astype(np.float32)
    stakes_arr = np.asarray(step_stakes, dtype=np.int64)
    uniq = np.unique(stakes_arr)
    if len(uniq) <= 1:
        return glob.astype(np.float32)
    out = glob.astype(np.float32)
    for st_val in uniq:
        mask = stakes_arr == st_val
        if int(np.sum(mask)) > 1:
            sub = adv_arr[mask]
            out[mask] = ((sub - sub.mean()) / (sub.std() + 1e-6)).astype(np.float32)
    return out


def _bc_actor_mask_for_episodes(
    infos: Sequence[Dict[str, Any]],
    bc_wins_only: bool,
    min_wins: int = 8,
) -> Tuple[List[bool], bool, int]:
    n_wins = sum(1 for inf in infos if inf.get("won"))
    use_wins_only = bool(bc_wins_only and n_wins >= min_wins)
    flags = [bool(inf.get("won")) if use_wins_only else True for inf in infos]
    return flags, use_wins_only, n_wins


def train_bc_warmstart(
    model: BalatroShopTransformer,
    deck: str,
    stake: int,
    bc_games: int,
    bc_epochs: int,
    lr: float,
    workers: int,
    device: str,
    seed_prefix: str = "RL_BC",
    pool: Optional[ProcessPoolExecutor] = None,
    gamma: float = 0.995,
    seed_offset: int = 0,
    bc_wins_only: bool = False,
) -> float:
    if bc_games <= 0 or bc_epochs <= 0:
        return 0.0
    tasks = [(deck, stake, f"{seed_prefix}_{deck}_{int(seed_offset) + i:04d}", float(gamma)) for i in range(bc_games)]
    t0 = time.time()
    if pool is not None:
        res = list(pool.map(_bc_episode_worker, tasks))
    elif workers <= 1:
        res = [_bc_episode_worker(t) for t in tasks]
    else:
        with ProcessPoolExecutor(
            max_workers=workers,
            mp_context=multiprocessing.get_context("spawn"),
        ) as ex:
            res = list(ex.map(_bc_episode_worker, tasks))

    infos = [r[-1] for r in res]
    ep_keep_flags, use_wins_only, n_wins = _bc_actor_mask_for_episodes(infos, bc_wins_only=bc_wins_only, min_wins=8)
    avg_a = sum(float(inf.get("ante", 1)) for inf in infos) / max(1, len(infos))
    if bc_wins_only and not use_wins_only:
        print(
            f"[BC] wins_only requested but only {n_wins}/{len(res)} wins (< 8); falling back to all episodes",
            flush=True,
        )

    all_obs: List[Dict[str, np.ndarray]] = []
    all_acts: List[int] = []
    all_swaps: List[int] = []
    all_rets: List[float] = []
    all_amask: List[float] = []
    for (ep_obs, ep_act, ep_swap, ep_ret, _), keep_actor in zip(res, ep_keep_flags):
        all_obs.extend(ep_obs)
        all_acts.extend(ep_act)
        all_swaps.extend(ep_swap)
        all_rets.extend(ep_ret)
        all_amask.extend([1.0 if keep_actor else 0.0] * len(ep_obs))

    if not all_obs:
        return 0.0

    swap_samples = sum(1 for sw, am in zip(all_swaps, all_amask) if sw >= 0 and am > 0.5)
    print(
        f"[BC] Teacher summary: win={n_wins}/{len(res)} ({100.0 * n_wins / max(1, len(res)):.1f}%) "
        f"| avgA={avg_a:.2f} | wins_only={use_wins_only} | swap_samples={swap_samples}",
        flush=True,
    )

    rets_arr = np.asarray(all_rets, dtype=np.float32)
    swaps_arr = np.asarray(all_swaps, dtype=np.int64)
    amask_arr = np.asarray(all_amask, dtype=np.float32)
    model.to(device)
    model.train()
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    n = len(all_obs)
    bs = min(256, max(16, n))
    rng = np.random.default_rng(42 + int(seed_offset))
    last_loss = 0.0

    for ep in range(1, bc_epochs + 1):
        perm = rng.permutation(n)
        ep_loss = 0.0
        steps = 0
        n_chunks = max(1, int(round(n / bs)))
        for idx in np.array_split(perm, n_chunks):
            if len(idx) == 0:
                continue
            batch = collate_obs([all_obs[i] for i in idx], device=device)
            tgt = torch.tensor([all_acts[i] for i in idx], dtype=torch.long, device=device)
            b_swaps = torch.from_numpy(swaps_arr[idx]).to(device)
            b_amask = torch.from_numpy(amask_arr[idx]).to(device) > 0.5
            ret_t = torch.from_numpy(rets_arr[idx]).to(device)
            logits, swap_logits, values = model.forward_policy(batch)
            if b_amask.any():
                ce_loss = F.cross_entropy(logits[b_amask], tgt[b_amask])
            else:
                ce_loss = logits.sum() * 0.0
            sw_pos = torch.nonzero((b_swaps >= 0) & b_amask, as_tuple=False).squeeze(-1)
            if sw_pos.numel() > 0:
                buy_slots = (tgt[sw_pos] - ACT_BUY_BASE).clamp(0, MAX_SHOP_ITEMS - 1)
                v_mask = batch["swap_sell_masks"][sw_pos, buy_slots].bool()
                v_logits = swap_logits[sw_pos, buy_slots].masked_fill(~v_mask, -1e9)
                swap_ce = F.cross_entropy(v_logits, b_swaps[sw_pos])
            else:
                swap_ce = swap_logits.sum() * 0.0
            vf_loss = F.smooth_l1_loss(values, ret_t, beta=0.5)
            loss = ce_loss + swap_ce + 0.25 * vf_loss
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            ep_loss += float(loss.item())
            steps += 1
        last_loss = ep_loss / max(1, steps)
        print(f"[BC] Epoch {ep}/{bc_epochs} | samples={n} | loss={last_loss:.4f} | dt={time.time()-t0:.1f}s", flush=True)
    return last_loss


def compute_gae(
    rewards: Sequence[float],
    values: Sequence[float],
    gamma: float = 0.99,
    lam: float = 0.95,
    gammas: Optional[Sequence[float]] = None,
    lams: Optional[Sequence[float]] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    T = len(rewards)
    adv = np.zeros(T, dtype=np.float32)
    last_gae = 0.0
    for t in reversed(range(T)):
        next_v = values[t + 1] if t + 1 < T else 0.0
        g_t = float(gammas[t]) if gammas is not None else float(gamma)
        l_t = float(lams[t]) if lams is not None else float(lam)
        delta = float(rewards[t]) + g_t * float(next_v) - float(values[t])
        last_gae = delta + g_t * l_t * last_gae
        adv[t] = last_gae
    ret = adv + np.asarray(values, dtype=np.float32)
    return adv, ret


def _linear_schedule(step: int, total: int, start: float, end: float) -> float:
    """Linearly interpolate from `start` to `end` over `total` steps."""
    if total <= 0:
        return float(start)
    frac = min(1.0, max(0.0, float(step) / float(total)))
    return float(start + (end - start) * frac)


def save_trainer_checkpoint(
    path: str | Path,
    model: BalatroShopTransformer,
    opt: torch.optim.Optimizer,
    update: int,
    total_games: int,
    total_steps: int,
    best_fitness: float,
    best_metrics: Dict[str, float],
    meta: Optional[Dict[str, Any]] = None,
    last_lr: Optional[float] = None,
    last_ent_coef: Optional[float] = None,
    curriculum_idx: int = 0,
    cur_stake: Optional[int] = None,
    promote_streak: int = 0,
) -> Path:
    """Atomically save full resumable trainer state (also compatible with `load_shop_policy`)."""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_name(p.name + ".tmp")
    payload: Dict[str, Any] = {
        "state_dict": model.state_dict(),
        "d_model": model.d_model,
        "nhead": model.nhead,
        "dim_feedforward": model.dim_feedforward,
        "num_layers": model.num_layers,
        "tokenizer_version": TOKENIZER_VERSION,
        "optimizer_state_dict": opt.state_dict(),
        "update": int(update),
        "total_games": int(total_games),
        "total_steps": int(total_steps),
        "best_fitness": float(best_fitness),
        "best_metrics": dict(best_metrics),
        "curriculum_idx": int(curriculum_idx),
        "promote_streak": int(promote_streak),
        "meta": meta or {},
    }
    if cur_stake is not None:
        payload["cur_stake"] = int(cur_stake)
    if last_lr is not None:
        payload["last_lr"] = float(last_lr)
    if last_ent_coef is not None:
        payload["last_ent_coef"] = float(last_ent_coef)
    torch.save(payload, tmp)
    os.replace(tmp, p)
    return p


def load_trainer_checkpoint(
    path: str | Path,
    model: BalatroShopTransformer,
    opt: torch.optim.Optimizer,
    device: str,
) -> Tuple[int, int, int, float, Dict[str, float]]:
    """Restore model, optimizer, and counters from a trainer or inference checkpoint."""
    ckpt = torch.load(Path(path), map_location=device, weights_only=False)
    ver = ckpt.get("tokenizer_version")
    if ver != TOKENIZER_VERSION:
        raise ValueError(
            f"Incompatible checkpoint tokenizer_version={ver!r}; expected {TOKENIZER_VERSION}"
        )
    model.load_state_dict(ckpt["state_dict"])
    if "optimizer_state_dict" in ckpt and ckpt["optimizer_state_dict"] is not None:
        opt.load_state_dict(ckpt["optimizer_state_dict"])
    return (
        int(ckpt.get("update", 0)),
        int(ckpt.get("total_games", 0)),
        int(ckpt.get("total_steps", 0)),
        float(ckpt.get("best_fitness", -1e9)),
        dict(ckpt.get("best_metrics", {})),
    )


def _append_metrics_jsonl(path: Path, record: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(record, ensure_ascii=False) + "\n")


def _truncate_metrics_jsonl(path: Path, max_update: int) -> None:
    """Atomically drop any stale metrics rows above `max_update` before appending on resume."""
    if not path.is_file():
        return
    kept: List[str] = []
    for raw in path.read_text(encoding="utf-8").splitlines():
        s = raw.strip()
        if not s:
            continue
        try:
            row = json.loads(s)
        except json.JSONDecodeError:
            continue
        if int(row.get("update", 0)) <= max_update:
            kept.append(json.dumps(row, ensure_ascii=False))
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(("\n".join(kept) + "\n") if kept else "", encoding="utf-8")
    os.replace(tmp, path)


def _parse_curriculum(spec: str, default_stake: int) -> List[Tuple[int, float]]:
    """Parse curriculum spec into `[(stake, promote_win_rate), ...]`."""
    s = (spec or "").strip().lower()
    if not s:
        return [(int(default_stake), 1.01)]
    if s == "auto":
        return [(1, 0.30), (4, 0.15), (6, 0.10), (8, 1.01)]
    stages: List[Tuple[int, float]] = []
    for part in s.split(","):
        p = part.strip()
        if not p:
            continue
        if ":" in p:
            st_str, th_str = p.split(":", 1)
            stages.append((int(st_str), float(th_str)))
        else:
            stages.append((int(p), 1.01))
    return stages or [(int(default_stake), 1.01)]


def _parse_stake_mix(spec: str, fallback_stake: int) -> List[Tuple[int, float]]:
    """Parse mixed-stake rollout weights like `'4:0.5,8:0.5'` into normalized `[(stake, prob), ...]`."""
    s = (spec or "").strip()
    if not s:
        return [(int(fallback_stake), 1.0)]
    items: List[Tuple[int, float]] = []
    for part in s.split(","):
        p = part.strip()
        if not p:
            continue
        if ":" in p:
            st_s, w_s = p.split(":", 1)
            w = max(0.0, float(w_s))
            if w > 0.0:
                items.append((int(st_s), w))
        else:
            items.append((int(p), 1.0))
    tot = sum(w for _, w in items)
    if tot <= 0.0:
        return [(int(fallback_stake), 1.0)]
    return [(st, w / tot) for st, w in items]


def _allocate_stake_mix(mix: Sequence[Tuple[int, float]], total_games: int) -> List[int]:
    if not mix:
        return [8] * total_games
    if len(mix) == 1:
        return [int(mix[0][0])] * total_games
    exact = [p * total_games for _, p in mix]
    counts = [int(math.floor(x)) for x in exact]
    rem = total_games - sum(counts)
    order = sorted(range(len(mix)), key=lambda i: exact[i] - counts[i], reverse=True)
    for idx in order[:rem]:
        counts[idx] += 1
    out: List[int] = []
    for (st, _), c in zip(mix, counts):
        out.extend([int(st)] * c)
    return out


def run_shop_rl_training(
    deck: str = "b_yellow",
    stake: int = 8,
    bc_games: int = 0,
    bc_epochs: int = 4,
    ppo_updates: int = 12,
    games_per_update: int = 64,
    ppo_epochs: int = 4,
    batch_size: int = 256,
    val_games: int = 120,
    lr: float = 3e-4,
    gamma: float = 0.995,
    ent_coef_start: float = 0.012,
    ent_coef_end: float = 0.002,
    vf_coef: float = 0.25,
    rollout_temp_start: float = 0.85,
    rollout_temp_end: float = 0.70,
    eval_every: int = 8,
    save_every: int = 5,
    rl_fast_rollout: bool = True,
    d_model: int = 128,
    nhead: int = 4,
    dim_feedforward: int = 256,
    num_layers: int = 4,
    workers: int = 0,
    device: str = "",
    out_path: str | Path = "balatro_ai/train/checkpoints/shop_transformer.pt",
    resume_path: Optional[str | Path] = None,
    latest_path: Optional[str | Path] = None,
    metrics_log: Optional[str | Path] = None,
    run_tag: str = "",
    seed_offset: int = 0,
    curriculum: str = "",
    stake_mix: str = "",
    promote_consecutive: int = 2,
    bc_wins_only: bool = False,
    critic_warmup_updates: int = 2,
    reset_schedule: bool = False,
    live_ports: str = "",
    live_speed: str = "20x",
) -> Tuple[BalatroShopTransformer, Dict[str, float]]:
    if not device:
        device = "cuda" if torch.cuda.is_available() else "cpu"
    parsed_ports = parse_live_ports(live_ports)
    if parsed_ports:
        n_workers = len(parsed_ports)
    else:
        n_workers = workers if workers > 0 else max(1, min(os.cpu_count() or 4, 12))
    stages = _parse_curriculum(curriculum, stake)

    out_p = Path(out_path)
    resolved_latest = Path(latest_path) if latest_path else out_p.with_suffix(".latest.pt")
    resolved_metrics = Path(metrics_log) if metrics_log else out_p.with_suffix(".metrics.jsonl")

    start_update = 0
    total_games = 0
    total_steps = 0
    best_fitness = -1e9
    best_metrics: Dict[str, float] = {}
    resumed = False
    saved_lr: Optional[float] = None
    saved_ent: Optional[float] = None
    saved_ckpt_stake: Optional[int] = None
    curriculum_idx = 0
    promote_streak = 0
    loaded_has_optimizer = False

    res_p = Path(resume_path) if resume_path else None
    if res_p is not None and res_p.is_file():
        ckpt_meta = torch.load(res_p, map_location="cpu", weights_only=False)
        ver = ckpt_meta.get("tokenizer_version")
        if ver != TOKENIZER_VERSION:
            raise ValueError(
                f"Incompatible resume checkpoint tokenizer_version={ver!r}; expected {TOKENIZER_VERSION}"
            )
        d_model = int(ckpt_meta.get("d_model", d_model))
        nhead = int(ckpt_meta.get("nhead", nhead))
        dim_feedforward = int(ckpt_meta.get("dim_feedforward", dim_feedforward))
        num_layers = int(ckpt_meta.get("num_layers", num_layers))
        loaded_has_optimizer = bool(ckpt_meta.get("optimizer_state_dict") is not None)
        if ckpt_meta.get("last_lr") is not None:
            saved_lr = float(ckpt_meta["last_lr"])
        if ckpt_meta.get("last_ent_coef") is not None:
            saved_ent = float(ckpt_meta["last_ent_coef"])
        if ckpt_meta.get("curriculum_idx") is not None:
            curriculum_idx = min(len(stages) - 1, max(0, int(ckpt_meta["curriculum_idx"])))
        if ckpt_meta.get("promote_streak") is not None:
            promote_streak = max(0, int(ckpt_meta["promote_streak"]))
        raw_cs = ckpt_meta.get("cur_stake")
        if raw_cs is None and isinstance(ckpt_meta.get("meta"), dict):
            raw_cs = ckpt_meta["meta"].get("stake")
        if raw_cs is not None:
            saved_ckpt_stake = int(raw_cs)
        del ckpt_meta

    model = BalatroShopTransformer(
        d_model=d_model,
        nhead=nhead,
        dim_feedforward=dim_feedforward,
        num_layers=num_layers,
    ).to(device)

    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)

    cross_stake_resume = False
    if res_p is not None:
        if res_p.is_file():
            start_update, total_games, total_steps, best_fitness, best_metrics = load_trainer_checkpoint(
                res_p, model, opt, device
            )
            resumed = True
            cross_stake_resume = (
                saved_ckpt_stake is not None and int(saved_ckpt_stake) != int(stages[curriculum_idx][0])
            )
            if not out_p.is_file() or cross_stake_resume:
                best_fitness = -1e9
                best_metrics = {}
                promote_streak = 0
            _truncate_metrics_jsonl(resolved_metrics, start_update)
            print(
                f"[RESUME] loaded {res_p} at update {start_update}/{ppo_updates} "
                f"(stake={stages[curriculum_idx][0]}, games={total_games}, steps={total_steps}, "
                f"best_fit={best_fitness:.4f}, layers={num_layers})",
                flush=True,
            )
        else:
            print(f"[RESUME] {res_p} not found; starting fresh from update 0", flush=True)

    if start_update >= ppo_updates:
        print(
            f"[RESUME] update {start_update} >= target {ppo_updates}; training already complete",
            flush=True,
        )
        return model.to("cpu"), best_metrics

    pool: Optional[ProcessPoolExecutor] = None
    mp_ctx = multiprocessing.get_context("spawn")
    single_live_cleanup = False
    if parsed_ports:
        print(
            f"[LIVE CLUSTER] Binding {len(parsed_ports)} worker(s) 1:1 to Balatro.exe ports {parsed_ports} (speed={live_speed})",
            flush=True,
        )
        if len(parsed_ports) == 1:
            _WORKER_CACHE["live_port"] = int(parsed_ports[0])
            _WORKER_CACHE["live_speed"] = str(live_speed or "20x")
            _WORKER_CACHE["live_client"] = BalatroClient(port=int(parsed_ports[0]), timeout=45.0)
            single_live_cleanup = True
        else:
            port_q = mp_ctx.Queue()
            for p_num in parsed_ports:
                port_q.put(int(p_num))
            pool = ProcessPoolExecutor(
                max_workers=len(parsed_ports),
                mp_context=mp_ctx,
                initializer=_init_live_worker,
                initargs=(port_q, str(live_speed or "20x")),
            )
    elif n_workers > 1:
        pool = ProcessPoolExecutor(
            max_workers=n_workers,
            mp_context=mp_ctx,
        )
    with tempfile.TemporaryDirectory(prefix="balatro_rl_") as tmp_dir:
        tmp_root = Path(tmp_dir)
        last_tmp_weights: List[Path] = []

        def _save_rollout_weights(tag: str) -> Union[str, Dict[str, Any]]:
            cpu_sd = {k: v.detach().cpu() for k, v in model.state_dict().items()}
            if pool is None:
                return cpu_sd
            wpath = tmp_root / f"weights_{tag}.pt"
            torch.save(cpu_sd, wpath)
            while len(last_tmp_weights) >= 2:
                old = last_tmp_weights.pop(0)
                try:
                    old.unlink(missing_ok=True)
                except OSError:
                    pass
            last_tmp_weights.append(wpath)
            return str(wpath)

        try:
            cur_stake = stages[curriculum_idx][0]
            if not resumed:
                train_bc_warmstart(
                    model=model,
                    deck=deck,
                    stake=cur_stake,
                    bc_games=bc_games,
                    bc_epochs=bc_epochs,
                    lr=max(lr, 5e-4),
                    workers=n_workers,
                    device=device,
                    seed_prefix=f"RL_BC_{run_tag}" if run_tag else "RL_BC",
                    pool=pool,
                    gamma=gamma,
                    seed_offset=seed_offset,
                    bc_wins_only=bc_wins_only,
                )

                if val_games > 0:
                    wref0 = _save_rollout_weights("init")
                    m0 = evaluate_shop_policy(
                        model,
                        deck=deck,
                        stake=cur_stake,
                        val_games=val_games,
                        workers=n_workers,
                        pool=pool,
                        weights_path=wref0 if isinstance(wref0, str) else None,
                    )
                    best_fitness = m0["fitness"]
                    best_metrics = m0
                    print(
                        f"[VAL init S{cur_stake}] win={int(m0['wins'])}/{int(m0['games'])} ({m0['win_rate']*100:.1f}%) "
                        f"| avgA={m0['avg_ante']:.2f} | A6+={m0['a6_plus_rate']*100:.1f}% "
                        f"| A1-3={int(m0['a1_3_early_deaths'])} | dead>=$17={int(m0['dead_with_17plus'])}",
                        flush=True,
                    )
                    save_shop_policy(out_p, model, meta={"deck": deck, "stake": cur_stake, "stage": "init", "metrics": m0, "run_tag": run_tag})

                # Fresh optimizer after BC warmstart so BC momentum does not leak into PPO.
                opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)

            critic_opt = torch.optim.AdamW(model.value_head.parameters(), lr=lr, weight_decay=0.0)
            rng = np.random.default_rng(123 + start_update + int(seed_offset))
            eff_lr_start = lr if (reset_schedule or not resumed or saved_lr is None) else min(lr, saved_lr)
            eff_lr_end = min(eff_lr_start, lr * 0.15)
            eff_ent_start = ent_coef_start if (reset_schedule or not resumed or saved_ent is None) else min(ent_coef_start, saved_ent)
            eff_ent_end = min(eff_ent_start, ent_coef_end)
            eff_temp_start = float(rollout_temp_start)
            eff_temp_end = min(eff_temp_start, float(rollout_temp_end))
            rem_total = max(0, ppo_updates - start_update)
            sched_start_upd = start_update
            sched_denom = max(1, rem_total - 1) if rem_total > 1 else 1
            tag_part = f"{run_tag}_" if run_tag else ""
            critic_warmup_rem = (
                int(critic_warmup_updates)
                if (resumed and (not loaded_has_optimizer or cross_stake_resume) and critic_warmup_updates > 0)
                else 0
            )

            for upd in range(start_update + 1, ppo_updates + 1):
                t0 = time.time()
                is_critic_warmup = critic_warmup_rem > 0
                rem_step = upd - sched_start_upd - 1
                cur_lr = _linear_schedule(rem_step, sched_denom, eff_lr_start, eff_lr_end)
                cur_ent = _linear_schedule(rem_step, sched_denom, eff_ent_start, eff_ent_end)
                cur_temp = _linear_schedule(rem_step, sched_denom, eff_temp_start, eff_temp_end)
                for pg in opt.param_groups:
                    pg["lr"] = cur_lr
                for pg in critic_opt.param_groups:
                    pg["lr"] = cur_lr

                wref = _save_rollout_weights(f"upd_{upd}")
                roll_stakes = (
                    _allocate_stake_mix(_parse_stake_mix(stake_mix, cur_stake), games_per_update)
                    if stake_mix.strip()
                    else [cur_stake] * games_per_update
                )
                tasks = [
                    (
                        deck,
                        roll_stakes[i],
                        f"PPO_{tag_part}U{upd}_{deck}_{int(seed_offset) + i:04d}",
                        wref,
                        model.d_model,
                        model.nhead,
                        model.dim_feedforward,
                        model.num_layers,
                        False,
                        bool(rl_fast_rollout),
                        float(cur_temp),
                    )
                    for i in range(games_per_update)
                ]
                if pool is None:
                    episodes = [_ppo_episode_worker(t) for t in tasks]
                else:
                    episodes = list(pool.map(_ppo_episode_worker, tasks))

                buf_obs: List[Dict[str, np.ndarray]] = []
                buf_acts: List[int] = []
                buf_swaps: List[int] = []
                buf_old_logp: List[float] = []
                buf_old_val: List[float] = []
                buf_adv: List[np.ndarray] = []
                buf_ret: List[np.ndarray] = []
                buf_stakes: List[int] = []
                infos: List[Dict[str, Any]] = []

                for ep_obs, ep_acts, ep_swaps, ep_logps, ep_vals, ep_rews, ep_is_nr, info in episodes:
                    infos.append(info)
                    if not ep_obs:
                        continue
                    ep_gammas = [gamma if nr else 1.0 for nr in ep_is_nr]
                    ep_lams = [0.95 if nr else 1.0 for nr in ep_is_nr]
                    adv, ret = compute_gae(
                        ep_rews, ep_vals, gamma=gamma, lam=0.95, gammas=ep_gammas, lams=ep_lams
                    )
                    buf_obs.extend(ep_obs)
                    buf_acts.extend(ep_acts)
                    buf_swaps.extend(ep_swaps)
                    buf_old_logp.extend(ep_logps)
                    buf_old_val.extend(ep_vals)
                    buf_adv.append(adv)
                    buf_ret.append(ret)
                    buf_stakes.extend([int(info.get("stake", cur_stake))] * len(ep_obs))

                if not buf_obs:
                    continue

                adv_arr = _normalize_advantages_by_stake(np.concatenate(buf_adv).astype(np.float32), buf_stakes)
                ret_arr = np.concatenate(buf_ret).astype(np.float32)

                acts_arr = np.asarray(buf_acts, dtype=np.int64)
                swaps_arr = np.asarray(buf_swaps, dtype=np.int64)
                old_lp_arr = np.asarray(buf_old_logp, dtype=np.float32)
                old_val_arr = np.asarray(buf_old_val, dtype=np.float32)
                ev = float(np.clip(1.0 - np.var(ret_arr - old_val_arr) / max(1e-6, float(np.var(ret_arr))), -1.0, 1.0))

                model.to(device)
                model.train()
                n_steps = len(buf_obs)
                bs = min(batch_size, max(16, n_steps))
                pi_sum = 0.0
                vf_sum = 0.0
                ent_sum = 0.0
                kl_total_sum = 0.0
                total_batches = 0

                if is_critic_warmup:
                    for p_name, p_param in model.named_parameters():
                        p_param.requires_grad_(p_name.startswith("value_head."))

                try:
                    for _ in range(ppo_epochs):
                        perm = rng.permutation(n_steps)
                        kl_sum = 0.0
                        kl_cnt = 0
                        stop_early = False
                        n_chunks = max(1, int(round(n_steps / bs)))
                        for idx in np.array_split(perm, n_chunks):
                            if len(idx) == 0:
                                continue
                            batch = collate_obs([buf_obs[i] for i in idx], device=device)
                            b_acts = torch.from_numpy(acts_arr[idx]).to(device)
                            b_swaps = torch.from_numpy(swaps_arr[idx]).to(device)
                            b_old_lp = torch.from_numpy(old_lp_arr[idx]).to(device)
                            b_old_v = torch.from_numpy(old_val_arr[idx]).to(device)
                            b_adv = torch.from_numpy(adv_arr[idx]).to(device)
                            b_ret = torch.from_numpy(ret_arr[idx]).to(device)

                            logits, swap_logits, values = model.forward_policy(batch)
                            t_logits = _tempered_masked_logits(logits, batch["legal_mask"], cur_temp)
                            dist = Categorical(logits=t_logits)
                            new_lp = dist.log_prob(b_acts)
                            ent_vec = dist.entropy()

                            swap_pos = torch.nonzero(b_swaps >= 0, as_tuple=False).squeeze(-1)
                            if swap_pos.numel() > 0:
                                buy_slots = (b_acts[swap_pos] - ACT_BUY_BASE).clamp(0, MAX_SHOP_ITEMS - 1)
                                v_mask = batch["swap_sell_masks"][swap_pos, buy_slots].bool()
                                v_logits = _tempered_masked_logits(swap_logits[swap_pos, buy_slots], v_mask, cur_temp)
                                v_dist = Categorical(logits=v_logits)
                                new_lp = new_lp.clone()
                                ent_vec = ent_vec.clone()
                                new_lp[swap_pos] = new_lp[swap_pos] + v_dist.log_prob(b_swaps[swap_pos])
                                ent_vec[swap_pos] = ent_vec[swap_pos] + v_dist.entropy()
                            ent = ent_vec.mean()

                            vf_loss_unclipped = F.smooth_l1_loss(values, b_ret, beta=0.5, reduction="none")
                            if is_critic_warmup:
                                vf_loss = vf_loss_unclipped.mean()
                            else:
                                v_pred_clipped = b_old_v + torch.clamp(values - b_old_v, -0.5, 0.5)
                                vf_loss_clipped = F.smooth_l1_loss(v_pred_clipped, b_ret, beta=0.5, reduction="none")
                                vf_loss = torch.max(vf_loss_unclipped, vf_loss_clipped).mean()

                            if is_critic_warmup:
                                pi_loss = logits.sum() * 0.0
                                critic_opt.zero_grad(set_to_none=True)
                                vf_loss.backward()
                                nn.utils.clip_grad_norm_(model.value_head.parameters(), 1.0)
                                critic_opt.step()
                            else:
                                log_ratio = new_lp - b_old_lp
                                ratio = torch.exp(log_ratio)
                                surr1 = ratio * b_adv
                                surr2 = torch.clamp(ratio, 0.8, 1.2) * b_adv
                                pi_loss = -torch.min(surr1, surr2).mean()
                                loss = pi_loss + float(vf_coef) * vf_loss - cur_ent * ent
                                opt.zero_grad(set_to_none=True)
                                loss.backward()
                                nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                                opt.step()

                            with torch.no_grad():
                                batch_kl = 0.0 if is_critic_warmup else float(((ratio - 1.0) - log_ratio).mean().item())
                            kl_sum += batch_kl
                            kl_cnt += 1
                            pi_sum += float(pi_loss.item())
                            vf_sum += float(vf_loss.item())
                            ent_sum += float(ent.item())
                            kl_total_sum += batch_kl
                            total_batches += 1
                            if (not is_critic_warmup) and batch_kl > 0.045:
                                stop_early = True
                                break
                        if (not is_critic_warmup) and (stop_early or (kl_cnt > 0 and (kl_sum / kl_cnt) > 0.03)):
                            break
                finally:
                    if is_critic_warmup:
                        for p_param in model.parameters():
                            p_param.requires_grad_(True)

                if is_critic_warmup:
                    critic_warmup_rem -= 1

                last_pi_loss = pi_sum / max(1, total_batches)
                last_vf_loss = vf_sum / max(1, total_batches)
                last_ent = ent_sum / max(1, total_batches)
                last_kl = kl_total_sum / max(1, total_batches)

                dt = max(1e-6, time.time() - t0)
                games_per_sec = float(len(infos)) / dt
                total_games += len(infos)
                total_steps += n_steps

                tr_sum = _summarize_infos(infos)
                tot_swaps = sum(int(inf.get("swaps", 0)) for inf in infos)
                swap_pct = 100.0 * float(tot_swaps) / float(max(1, n_steps))
                mix_tag = ""
                if stake_mix.strip():
                    by_st: Dict[int, List[Dict[str, Any]]] = {}
                    for inf in infos:
                        by_st.setdefault(int(inf.get("stake", cur_stake)), []).append(inf)
                    mix_tag = " [" + " ".join(
                        f"S{st}:{sum(1 for r in rs if r.get('won'))}/{len(rs)}"
                        for st, rs in sorted(by_st.items())
                    ) + "]"
                print(
                    f"[PPO {upd:02d}/{ppo_updates} S{cur_stake}] games={total_games} steps={n_steps} ({games_per_sec:.2f}g/s) | "
                    f"rollout win={int(tr_sum['wins'])}/{int(tr_sum['games'])} ({tr_sum['win_rate']*100:.1f}%){mix_tag} "
                    f"avgA={tr_sum['avg_ante']:.2f} swaps={swap_pct:.1f}% | pi={last_pi_loss:.3f} vf={last_vf_loss:.3f} "
                    f"ev={ev:.3f} ent={last_ent:.3f} kl={last_kl:.4f} lr={cur_lr:.2e} ec={cur_ent:.4f} T={cur_temp:.2f} | dt={dt:.1f}s",
                    flush=True,
                )

                vm: Optional[Dict[str, float]] = None
                improved = False
                promoted = False
                eval_stake = cur_stake
                eval_curriculum_idx = curriculum_idx
                if val_games > 0 and (upd % max(1, eval_every) == 0 or upd == ppo_updates):
                    wref_v = _save_rollout_weights(f"val_{upd}")
                    vm = evaluate_shop_policy(
                        model,
                        deck=deck,
                        stake=cur_stake,
                        val_games=val_games,
                        workers=n_workers,
                        pool=pool,
                        weights_path=wref_v if isinstance(wref_v, str) else None,
                    )
                    improved = vm["fitness"] > best_fitness + 1e-6
                    print(
                        f"  [VAL {upd:02d} S{cur_stake}] win={int(vm['wins'])}/{int(vm['games'])} ({vm['win_rate']*100:.1f}%) "
                        f"| avgA={vm['avg_ante']:.2f} | A6+={vm['a6_plus_rate']*100:.1f}% "
                        f"| A1-3={int(vm['a1_3_early_deaths'])} | dead>=$17={int(vm['dead_with_17plus'])} "
                        f"{'*BEST*' if improved else ''}",
                        flush=True,
                    )
                    if improved:
                        best_fitness = vm["fitness"]
                        best_metrics = vm
                        save_shop_policy(
                            out_p,
                            model,
                            meta={"deck": deck, "stake": cur_stake, "update": upd, "total_games": total_games, "metrics": vm, "run_tag": run_tag},
                        )
                    if curriculum_idx + 1 < len(stages):
                        if vm["win_rate"] >= stages[curriculum_idx][1]:
                            promote_streak += 1
                        else:
                            promote_streak = 0
                        if promote_streak >= max(1, int(promote_consecutive)):
                            milestone_p = out_p.with_name(f"{out_p.stem}.stake{cur_stake}.pt")
                            save_shop_policy(
                                milestone_p,
                                model,
                                meta={"deck": deck, "stake": cur_stake, "update": upd, "total_games": total_games, "metrics": vm, "run_tag": run_tag},
                            )
                            prev_stake = cur_stake
                            curriculum_idx += 1
                            cur_stake = stages[curriculum_idx][0]
                            best_fitness = -1e9
                            best_metrics = {}
                            promote_streak = 0
                            promoted = True
                            critic_warmup_rem = max(critic_warmup_rem, max(0, int(critic_warmup_updates)))
                            sched_start_upd = upd
                            rem_after_prom = max(1, ppo_updates - upd)
                            sched_denom = max(1, rem_after_prom - 1) if rem_after_prom > 1 else 1
                            eff_lr_start = min(lr, cur_lr)
                            eff_lr_end = min(eff_lr_start, lr * 0.15)
                            eff_ent_start = min(ent_coef_start, cur_ent)
                            eff_ent_end = min(eff_ent_start, ent_coef_end)
                            eff_temp_start = min(float(rollout_temp_start), cur_temp)
                            eff_temp_end = min(eff_temp_start, float(rollout_temp_end))
                            print(
                                f"  [CURRICULUM] Promoted Stake {prev_stake} -> Stake {cur_stake} at update {upd} "
                                f"(val_win={vm['win_rate']*100:.1f}% >= {stages[curriculum_idx - 1][1]*100:.1f}%, streak={promote_consecutive})",
                                flush=True,
                            )

                if upd % max(1, save_every) == 0 or upd == ppo_updates or improved or promoted:
                    save_trainer_checkpoint(
                        resolved_latest,
                        model=model,
                        opt=opt,
                        update=upd,
                        total_games=total_games,
                        total_steps=total_steps,
                        best_fitness=best_fitness,
                        best_metrics=best_metrics,
                        meta={"deck": deck, "stake": cur_stake, "run_tag": run_tag, "seed_offset": int(seed_offset)},
                        last_lr=cur_lr,
                        last_ent_coef=cur_ent,
                        curriculum_idx=curriculum_idx,
                        cur_stake=cur_stake,
                        promote_streak=promote_streak,
                    )

                _append_metrics_jsonl(
                    resolved_metrics,
                    {
                        "ts": time.time(),
                        "update": int(upd),
                        "stake": int(eval_stake),
                        "curriculum_idx": int(eval_curriculum_idx),
                        "total_games": int(total_games),
                        "total_steps": int(total_steps),
                        "dt_sec": round(dt, 3),
                        "games_per_sec": round(games_per_sec, 4),
                        "lr": float(cur_lr),
                        "ent_coef": float(cur_ent),
                        "rollout_temp": round(float(cur_temp), 3),
                        "critic_warmup": bool(is_critic_warmup),
                        "swap_pct": round(swap_pct, 2),
                        "rollout": tr_sum,
                        "pi_loss": round(last_pi_loss, 5),
                        "vf_loss": round(last_vf_loss, 5),
                        "ev": round(ev, 4),
                        "entropy": round(last_ent, 5),
                        "kl": round(last_kl, 6),
                        "val": vm,
                    },
                )

            if val_games <= 0:
                save_shop_policy(out_p, model, meta={"deck": deck, "stake": cur_stake, "update": ppo_updates, "total_games": total_games, "run_tag": run_tag})
        finally:
            if pool is not None:
                pool.shutdown(wait=True)
            if single_live_cleanup:
                cli_clean = _WORKER_CACHE.pop("live_client", None)
                _WORKER_CACHE.pop("live_port", None)
                _WORKER_CACHE.pop("live_speed", None)
                if cli_clean is not None:
                    cli_clean.close()
    return model.to("cpu"), best_metrics


def main() -> int:
    ap = argparse.ArgumentParser(description="Train Attention Shop Transformer via Free-Space PPO (Pure RL or BC+PPO)")
    ap.add_argument("--deck", default="b_yellow")
    ap.add_argument("--stake", type=int, default=8)
    ap.add_argument("--bc-games", type=int, default=0)
    ap.add_argument("--bc-epochs", type=int, default=4)
    ap.add_argument("--ppo-updates", type=int, default=12)
    ap.add_argument("--games-per-update", type=int, default=64)
    ap.add_argument("--ppo-epochs", type=int, default=4)
    ap.add_argument("--batch-size", type=int, default=256)
    ap.add_argument("--val-games", type=int, default=120)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--gamma", type=float, default=0.995)
    ap.add_argument("--ent-coef-start", type=float, default=0.012)
    ap.add_argument("--ent-coef-end", type=float, default=0.002)
    ap.add_argument("--vf-coef", type=float, default=0.25)
    ap.add_argument("--rollout-temp-start", type=float, default=0.85)
    ap.add_argument("--rollout-temp-end", type=float, default=0.70)
    ap.add_argument("--eval-every", type=int, default=8)
    ap.add_argument("--save-every", type=int, default=5)
    ap.add_argument("--no-rl-fast-rollout", action="store_true")
    ap.add_argument("--d-model", type=int, default=128)
    ap.add_argument("--nhead", type=int, default=4)
    ap.add_argument("--dim-ff", type=int, default=256)
    ap.add_argument("--num-layers", type=int, default=4)
    ap.add_argument("--workers", type=int, default=0)
    ap.add_argument("--device", default="")
    ap.add_argument("--out", default="balatro_ai/train/checkpoints/shop_transformer.pt")
    ap.add_argument("--resume", default="")
    ap.add_argument("--latest-out", default="")
    ap.add_argument("--metrics-log", default="")
    ap.add_argument("--run-tag", default="")
    ap.add_argument("--seed-offset", type=int, default=0)
    ap.add_argument("--curriculum", default="", help="Stake curriculum: '', 'auto' (1->4->6->8), or '1:0.3,6:0.1,8:1.01'")
    ap.add_argument("--stake-mix", default="", help="Mixed-stake rollout weights, e.g. '4:0.5,8:0.5'")
    ap.add_argument("--promote-consecutive", type=int, default=2, help="Consecutive VAL passes required to promote")
    ap.add_argument("--bc-wins-only", action="store_true", help="Filter BC actor CE loss to winning teacher episodes")
    ap.add_argument("--critic-warmup-updates", type=int, default=2, help="Critic-only warmup updates when resuming weights-only .pt")
    ap.add_argument("--reset-schedule", action="store_true", help="Ignore checkpoint saved_lr/saved_ent and restart schedule from --lr/--ent-coef-start")
    ap.add_argument("--live-ports", default="12346-12353", help="Live Balatro.exe TCP ports (e.g. '12346-12353' for 8 windows); headless CLI training is retired")
    ap.add_argument("--live-speed", default="20x", help="Live Balatro.exe speed ('20x' visual fast mode or 'turbo')")
    ap.add_argument("--allow-headless-test", action="store_true", help="Internal flag for offline CI tests only")
    args = ap.parse_args()

    ports = parse_live_ports(args.live_ports)
    if not ports and not args.allow_headless_test:
        raise SystemExit(
            "ERROR: Headless training is disabled. Provide --live-ports (default: 12346-12353) and start the 8 live windows via start_8win_live.bat."
        )
    if ports:
        import socket as _sock_mod

        missing_ports: List[int] = []
        for p_num in ports:
            try:
                with _sock_mod.create_connection(("127.0.0.1", p_num), timeout=0.35) as s:
                    s.settimeout(1.0)
                    s.sendall(b'{"action":"ping"}\n')
                    if b'"ok":true' not in s.recv(1024):
                        missing_ports.append(p_num)
            except OSError:
                missing_ports.append(p_num)
        if missing_ports:
            raise SystemExit(
                f"ERROR: Could not connect to live Balatro.exe window(s) on port(s) {missing_ports}.\n"
                f"Please double-click 'start_8win_live.bat' (or run .\\scripts\\start_live_balatro_cluster.ps1 -Count {len(ports)}) on your desktop first!"
            )

    run_shop_rl_training(
        deck=args.deck,
        stake=args.stake,
        bc_games=args.bc_games,
        bc_epochs=args.bc_epochs,
        ppo_updates=args.ppo_updates,
        games_per_update=args.games_per_update,
        ppo_epochs=args.ppo_epochs,
        batch_size=args.batch_size,
        val_games=args.val_games,
        lr=args.lr,
        gamma=args.gamma,
        ent_coef_start=args.ent_coef_start,
        ent_coef_end=args.ent_coef_end,
        vf_coef=args.vf_coef,
        rollout_temp_start=args.rollout_temp_start,
        rollout_temp_end=args.rollout_temp_end,
        eval_every=args.eval_every,
        save_every=args.save_every,
        rl_fast_rollout=not args.no_rl_fast_rollout,
        d_model=args.d_model,
        nhead=args.nhead,
        dim_feedforward=args.dim_ff,
        num_layers=args.num_layers,
        workers=args.workers,
        device=args.device,
        out_path=args.out,
        resume_path=args.resume or None,
        latest_path=args.latest_out or None,
        metrics_log=args.metrics_log or None,
        run_tag=args.run_tag,
        seed_offset=args.seed_offset,
        curriculum=args.curriculum,
        stake_mix=args.stake_mix,
        promote_consecutive=args.promote_consecutive,
        bc_wins_only=args.bc_wins_only,
        critic_warmup_updates=args.critic_warmup_updates,
        reset_schedule=args.reset_schedule,
        live_ports=args.live_ports,
        live_speed=args.live_speed,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
